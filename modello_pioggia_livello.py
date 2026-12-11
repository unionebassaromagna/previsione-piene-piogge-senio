"""
modello_pioggia_livello.py
Allineamento storico pioggia-livelli (ARPAE SIMC + idrometri Senio),
addestramento del modello ML pioggia -> livello a monte (Casola Valsenio / Tebano)
con variabili di cumulata mobile (1h, 3h, 6h, 12h, 24h) e conversione della stima
di picco in input compatibile con `propagazione_picchi.propagate_peaks`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from meteo_arpae_rt import compute_areal_rainfall, fetch_arpae_observed_precip
from pesi_bacino import WEIGHTS_CACHE_PATH, load_weights_cache
from propagazione_picchi import load_propagation_model, propagate_peaks

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DATA_PATH = BASE_DIR / "dati_puliti_senio.csv"
ALIGNED_CACHE_PATH = BASE_DIR / "storico_pioggia_livelli_senio.csv"
MODEL_BUNDLE_PATH = BASE_DIR / "modello_pioggia_livello.joblib"
METRICS_PATH = BASE_DIR / "metriche_pioggia_livello.json"
_RUNTIME_BUNDLE_CACHE: Optional[dict] = None

UPSTREAM_STATIONS = ("Tebano", "Casola Valsenio")
ROLLING_WINDOWS_H = (1, 3, 6, 12, 24)
API_SATURATION_MAX_MM = 42.0    # API riferimento feature ML
SOIL_RESERVOIR_MAX_MM = 235.0   # Capacità idrica suolo argilloso-marnoso bacino (100% saturazione)
SOIL_HOURLY_DECAY = 0.99907     # Ritenzione alta (da 75% a 60% in 10 giorni = 240h senza pioggia)
DEFAULT_SOIL_SATURATION_PCT = 50.0

FEATURE_COLS = [
    "rain_1h",
    "rain_3h",
    "rain_6h",
    "rain_12h",
    "rain_24h",
    "senio_3h",
    "senio_6h",
    "senio_12h",
    "sintria_3h",
    "sintria_6h",
    "sintria_12h",
    "rain_1h_lag1",
    "rain_1h_lag2",
    "api_decay",
]


def saturation_pct_to_api(soil_saturation_pct: float) -> float:
    """Converte il percentile iniziale di saturazione del terreno (0-100) in API iniziale (mm)."""
    pct = float(np.clip(soil_saturation_pct, 0.0, 100.0))
    return round(API_SATURATION_MAX_MM * (pct / 100.0), 3)


def saturation_runoff_factor(soil_saturation_pct: Optional[float]) -> float:
    """
    Fattore fisico istantaneo di deflusso in funzione della saturazione attuale del terreno (%):
    -   0%: 0.65 (terreno molto asciutto, forte infiltrazione)
    -  50%: 0.90 (umidità iniziale media pre-evento)
    -  75%: 1.10 (terreno inumidito dalle piogge in corso)
    - 100%: 1.50 (terreno completamente saturo, massimo deflusso superficiale)
    Calibrato per lavorare dinamicamente ora per ora senza raddoppiare l'effetto già
    appreso dal modello ML sugli eventi storici.
    """
    if soil_saturation_pct is None:
        return 1.0
    pct = float(np.clip(soil_saturation_pct, 0.0, 100.0))
    if pct <= 50.0:
        return round(0.65 + 0.25 * (pct / 50.0), 4)
    if pct <= 78.0:
        return round(0.90 + 0.16 * ((pct - 50.0) / 28.0), 4)
    return round(1.06 + 0.44 * ((pct - 78.0) / 22.0), 4)


def compute_dynamic_soil_saturation(
    rain_1h: pd.Series,
    initial_saturation_pct: Optional[float] = DEFAULT_SOIL_SATURATION_PCT,
    anchor_ts: Optional[pd.Timestamp] = None,
) -> Tuple[pd.Series, pd.Series]:
    """
    Calcola l'evoluzione dinamica ora per ora della saturazione del terreno (`saturazione_pct`, 0-100%)
    e del relativo fattore di deflusso istantaneo (`runoff_k_series`, 0.65..1.50) in base sia alla
    pioggia caduta (osservata) sia alla pioggia prevista.
    """
    idx = rain_1h.index
    if initial_saturation_pct is None:
        sat_s = pd.Series(np.full(len(idx), 50.0), index=idx, dtype=float)
        rk_s = pd.Series(np.ones(len(idx), dtype=float), index=idx, dtype=float)
        return sat_s, rk_s

    init_pct = float(np.clip(initial_saturation_pct, 0.0, 100.0))
    init_mm = SOIL_RESERVOIR_MAX_MM * (init_pct / 100.0)
    vals = rain_1h.fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)

    sat_out = np.zeros(len(vals), dtype=float)
    rk_out = np.zeros(len(vals), dtype=float)
    soil_mm = init_mm
    anchored = anchor_ts is None

    for i, (ts, r) in enumerate(zip(idx, vals)):
        # Nei terreni argillosi saturi solo una frazione della pioggia si infiltra nei pori
        # (il resto defluisce in superficie); a pioggia zero infil=0 e agisce solo il lento drenaggio
        sat_frac = np.clip(soil_mm / SOIL_RESERVOIR_MAX_MM, 0.0, 1.0)
        infil = r * max(0.25, 1.0 - 0.65 * sat_frac)

        if not anchored:
            if ts >= anchor_ts:
                soil_mm = max(soil_mm, init_mm) + infil
                anchored = True
            else:
                soil_mm = max(init_mm, soil_mm * SOIL_HOURLY_DECAY + infil)
        else:
            soil_mm = soil_mm * SOIL_HOURLY_DECAY + infil

        soil_mm = min(soil_mm, SOIL_RESERVOIR_MAX_MM)
        pct_i = float(np.clip(100.0 * soil_mm / SOIL_RESERVOIR_MAX_MM, 0.0, 100.0))
        sat_out[i] = round(pct_i, 1)
        rk_out[i] = saturation_runoff_factor(pct_i)

    return pd.Series(sat_out, index=idx, dtype=float), pd.Series(rk_out, index=idx, dtype=float)


def _compute_api(
    rain_1h: pd.Series,
    decay: float = 0.92,
    initial_api: float = 0.0,
    anchor_ts: Optional[pd.Timestamp] = None,
) -> pd.Series:
    vals = rain_1h.fillna(0.0).to_numpy(dtype=float)
    idx = rain_1h.index
    out = np.zeros_like(vals)
    init_val = max(0.0, float(initial_api))
    if anchor_ts is None:
        acc = init_val
        for i, r in enumerate(vals):
            acc = acc * decay + max(0.0, r)
            out[i] = acc
    else:
        acc = 0.0
        anchored = False
        for i, (ts, r) in enumerate(zip(idx, vals)):
            if not anchored and ts >= anchor_ts:
                acc = init_val + max(0.0, r)
                anchored = True
            else:
                acc = acc * decay + max(0.0, r)
            out[i] = acc
    return pd.Series(out, index=idx, dtype=float)


def build_rainfall_features(
    areal_df: pd.DataFrame,
    soil_saturation_pct: Optional[float] = None,
    anchor_ts: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Costruisce le feature di precipitazione areale (cumulate mobili 1h, 3h, 6h, 12h, 24h,
    contributo separato Senio/Sintria, lag brevi e indice API inizializzato col percentile
    di saturazione del terreno all'istante `anchor_ts` se fornito).
    """
    df = areal_df.sort_index().copy()
    tot = df["pioggia_totale_mm"].fillna(0.0).clip(lower=0.0)
    sen = df.get("pioggia_senio_mm", tot).fillna(tot).clip(lower=0.0)
    sin = df.get("pioggia_sintria_mm", tot).fillna(tot).clip(lower=0.0)

    feat = pd.DataFrame(index=df.index)
    for w in ROLLING_WINDOWS_H:
        feat[f"rain_{w}h"] = tot.rolling(w, min_periods=1).sum()

    for w in (3, 6, 12):
        feat[f"senio_{w}h"] = sen.rolling(w, min_periods=1).sum()
        feat[f"sintria_{w}h"] = sin.rolling(w, min_periods=1).sum()

    feat["rain_1h_lag1"] = tot.shift(1).fillna(0.0)
    feat["rain_1h_lag2"] = tot.shift(2).fillna(0.0)
    init_api = saturation_pct_to_api(soil_saturation_pct) if soil_saturation_pct is not None else 0.0
    feat["api_decay"] = _compute_api(tot, decay=0.92, initial_api=init_api, anchor_ts=anchor_ts)
    feat["saturazione_pct"] = np.clip(100.0 * feat["api_decay"] / API_SATURATION_MAX_MM, 0.0, 100.0).round(1)
    return feat


def build_historical_rainfall_level_dataset(
    clean_csv_path: Path = CLEAN_DATA_PATH,
    weights_path: Path = WEIGHTS_CACHE_PATH,
    local_gz_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Allinea gli eventi idrometrici presenti in `dati_puliti_senio.csv` con le
    precipitazioni storiche ARPAE SIMC (B13011) calcolando la pioggia areale su
    Senio, Sintria e bacino totale.
    Restituisce `(aligned_df, events_report)`.
    """
    if use_cache and ALIGNED_CACHE_PATH.exists():
        cached = pd.read_csv(ALIGNED_CACHE_PATH, parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
        report: Dict[str, dict] = {}
        for ev, grp in cached.groupby("evento"):
            has_levels = any(st in grp.columns and grp[st].notna().any() for st in UPSTREAM_STATIONS)
            has_rain = grp["pioggia_totale_mm"].notna().any()
            report[str(ev)] = {
                "rows_1h": int(len(grp)),
                "has_rain": bool(has_rain),
                "has_levels": bool(has_levels),
                "total_rain_mm": round(float(grp["pioggia_totale_mm"].fillna(0.0).sum()), 2),
                "start_utc": str(grp.index.min()),
                "end_utc": str(grp.index.max()),
            }
        return cached, report

    if not clean_csv_path.exists():
        raise FileNotFoundError(f"Dataset idrometrico non trovato: {clean_csv_path}")

    weights = load_weights_cache(weights_path)
    if weights is None:
        raise FileNotFoundError(f"Pesi bacino non trovati: {weights_path}")
    stations = list(weights["weights"].keys())

    df_lvl = pd.read_csv(clean_csv_path, parse_dates=["timestamp_utc"])
    monthly_cache: Dict[str, pd.DataFrame] = {}
    frames: List[pd.DataFrame] = []
    events_report: Dict[str, dict] = {}

    for ev_name, grp in df_lvl.groupby("evento"):
        grp_idx = grp.set_index("timestamp_utc").sort_index()
        lvl_cols = [c for c in UPSTREAM_STATIONS if c in grp_idx.columns]
        lvl_1h = grp_idx[lvl_cols].resample("1h").mean()

        t_min = lvl_1h.index.min() - pd.Timedelta(hours=24)
        t_max = lvl_1h.index.max()
        months = sorted({t.strftime("%Y-%m") for t in pd.date_range(t_min, t_max, freq="1D")})

        areal_parts = []
        for ym in months:
            if ym not in monthly_cache:
                gz_file = (local_gz_dir / f"{ym}.json.gz") if local_gz_dir else None
                try:
                    obs_st = fetch_arpae_observed_precip(
                        stations,
                        year_month=ym,
                        last_hours=0,
                        local_gz_path=gz_file,
                    )
                    if not obs_st.empty:
                        monthly_cache[ym] = compute_areal_rainfall(obs_st, weights_payload=weights)
                    else:
                        monthly_cache[ym] = pd.DataFrame()
                except Exception:
                    monthly_cache[ym] = pd.DataFrame()
            if not monthly_cache[ym].empty:
                areal_parts.append(monthly_cache[ym])

        if not areal_parts:
            events_report[str(ev_name)] = {
                "rows_1h": int(len(lvl_1h)),
                "has_rain": False,
                "has_levels": bool(not lvl_1h.empty),
                "total_rain_mm": 0.0,
            }
            continue

        areal_ev = pd.concat(areal_parts).sort_index()
        areal_ev = areal_ev[~areal_ev.index.duplicated(keep="first")]
        areal_win = areal_ev.loc[(areal_ev.index >= t_min) & (areal_ev.index <= t_max)].copy()
        feat_win = build_rainfall_features(areal_win)

        joined = areal_win[
            ["pioggia_totale_mm", "pioggia_senio_mm", "pioggia_sintria_mm", "n_stazioni_attive"]
        ].join(feat_win, how="left")
        joined = joined.join(lvl_1h, how="left")
        joined["evento"] = str(ev_name)

        # Conserva solo le righe in cui abbiamo livelli idrometrici (le 24h precedenti servivano per le cumulate)
        valid_lvl = joined[joined[lvl_cols].notna().any(axis=1)].copy()
        frames.append(valid_lvl)

        events_report[str(ev_name)] = {
            "rows_1h": int(len(valid_lvl)),
            "has_rain": bool(valid_lvl["pioggia_totale_mm"].notna().any()),
            "has_levels": bool(not valid_lvl.empty),
            "total_rain_mm": round(float(areal_win["pioggia_totale_mm"].fillna(0.0).sum()), 2),
            "start_utc": str(valid_lvl.index.min()) if not valid_lvl.empty else None,
            "end_utc": str(valid_lvl.index.max()) if not valid_lvl.empty else None,
        }

    if not frames:
        return pd.DataFrame(), events_report

    aligned = pd.concat(frames).sort_index()
    aligned.index.name = "timestamp_utc"
    aligned.to_csv(ALIGNED_CACHE_PATH)
    return aligned, events_report


def train_rainfall_level_models(
    aligned_df: pd.DataFrame,
    stations: Sequence[str] = UPSTREAM_STATIONS,
    save_artifacts: bool = True,
) -> Tuple[dict, dict]:
    """
    Addestra un modello ML (ensemble Ridge + RandomForest) per stimare il livello
    idrometrico orario a monte a partire dalle cumulate mobili di pioggia areale.
    Include un fallback parametrico sicuro se i dati storici sono limitati (< 24 ore).
    """
    models_dict: Dict[str, dict] = {}
    metrics_dict: Dict[str, dict] = {}

    for st in stations:
        if aligned_df.empty or st not in aligned_df.columns:
            models_dict[st] = {"mode": "fallback", "base_level_m": 0.5 if st == "Tebano" else -1.0}
            metrics_dict[st] = {"mode": "fallback", "n_samples": 0}
            continue

        sub = aligned_df.dropna(subset=[st]).copy()
        if len(sub) < 24:
            base_lvl = float(sub[st].median()) if not sub.empty else (0.5 if st == "Tebano" else -1.0)
            models_dict[st] = {"mode": "fallback", "base_level_m": base_lvl}
            metrics_dict[st] = {"mode": "fallback", "n_samples": int(len(sub))}
            continue

        X = sub[FEATURE_COLS].fillna(0.0).to_numpy(dtype=float)
        y = sub[st].to_numpy(dtype=float)

        ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0))])
        rf = RandomForestRegressor(
            n_estimators=150,
            max_depth=5,
            min_samples_leaf=3,
            random_state=42,
        )
        ridge.fit(X, y)
        rf.fit(X, y)

        pred_in = 0.45 * ridge.predict(X) + 0.55 * rf.predict(X)
        rmse = float(np.sqrt(np.mean((y - pred_in) ** 2)))
        mae = float(np.mean(np.abs(y - pred_in)))

        models_dict[st] = {
            "mode": "ml_ensemble",
            "ridge": ridge,
            "rf": rf,
            "feature_cols": list(FEATURE_COLS),
            "min_level_m": float(np.min(y)),
            "max_level_m": float(np.max(y)),
            "base_level_m": float(np.quantile(y, 0.10)),
        }
        metrics_dict[st] = {
            "mode": "ml_ensemble",
            "n_samples": int(len(sub)),
            "rmse_m": round(rmse, 3),
            "mae_m": round(mae, 3),
            "min_obs_m": round(float(np.min(y)), 3),
            "max_obs_m": round(float(np.max(y)), 3),
        }

    global _RUNTIME_BUNDLE_CACHE
    bundle = {
        "basin": "Fiume Senio + Sintria",
        "sklearn_version": sklearn.__version__,
        "feature_cols": list(FEATURE_COLS),
        "models": models_dict,
    }
    _RUNTIME_BUNDLE_CACHE = bundle
    if save_artifacts:
        try:
            joblib.dump(bundle, MODEL_BUNDLE_PATH)
            METRICS_PATH.write_text(json.dumps(metrics_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    return bundle, metrics_dict


def load_or_train_rain_level_bundle(path: Path = MODEL_BUNDLE_PATH) -> dict:
    """
    Carica `modello_pioggia_livello.joblib` in modo tollerante alle differenze di versione
    Python / scikit-learn (es. Windows locale vs Linux Python 3.14 su Streamlit Cloud).
    Se il file manca, è incompatibile o fallisce `joblib.load`, ri-addestra al volo in ~0.15s
    da `storico_pioggia_livelli_senio.csv` e mantiene il bundle in cache RAM.
    """
    global _RUNTIME_BUNDLE_CACHE
    if _RUNTIME_BUNDLE_CACHE is not None:
        return _RUNTIME_BUNDLE_CACHE

    bundle = None
    if path.exists():
        try:
            loaded = joblib.load(path)
            if (
                isinstance(loaded, dict)
                and loaded.get("sklearn_version") == sklearn.__version__
                and "models" in loaded
            ):
                bundle = loaded
        except Exception:
            bundle = None

    if bundle is None:
        aligned_auto, _ = build_historical_rainfall_level_dataset(use_cache=True)
        bundle, _ = train_rainfall_level_models(aligned_auto, save_artifacts=True)

    _RUNTIME_BUNDLE_CACHE = bundle
    return bundle


def _fallback_predict(feat_df: pd.DataFrame, base_level_m: float) -> np.ndarray:
    """Stima empirica di fallback basata sulle cumulate 3h, 12h e 24h."""
    r3 = feat_df["rain_3h"].to_numpy(dtype=float)
    r12 = feat_df["rain_12h"].to_numpy(dtype=float)
    r24 = feat_df["rain_24h"].to_numpy(dtype=float)
    return base_level_m + 0.025 * r3 + 0.020 * r12 + 0.012 * r24


def predict_upstream_levels(
    rainfall_df: pd.DataFrame,
    bundle: Optional[dict] = None,
    current_levels: Optional[Dict[str, float]] = None,
    forecast_start_utc: Optional[pd.Timestamp] = None,
    soil_saturation_pct: Optional[float] = None,
    saturation_anchor_ts: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Dato un DataFrame di pioggia areale (es. serie unificata osservato + previsto a +48h),
    stima l'evoluzione oraria del livello a monte e individua il picco previsto.
    La saturazione del terreno (`saturazione_pct`) e il fattore di deflusso (`runoff_k`)
    evolvono dinamicamente ora per ora seguendo le piogge osservate e previste.
    """
    if bundle is None:
        bundle = load_or_train_rain_level_bundle(MODEL_BUNDLE_PATH)

    sorted_df = rainfall_df.sort_index()
    if forecast_start_utc is not None:
        fc_mask = sorted_df.index >= forecast_start_utc
    elif "source" in sorted_df.columns and (sorted_df["source"] == "previsto").any():
        fc_mask = sorted_df["source"] == "previsto"
    else:
        fc_mask = pd.Series(True, index=sorted_df.index)

    t0_anchor = saturation_anchor_ts if saturation_anchor_ts is not None else (
        sorted_df.index[fc_mask][0] if fc_mask.any() else None
    )
    feat_df = build_rainfall_features(
        sorted_df,
        soil_saturation_pct=None,
        anchor_ts=None,
    )
    sat_series, rk_series = compute_dynamic_soil_saturation(
        sorted_df["pioggia_totale_mm"],
        initial_saturation_pct=soil_saturation_pct,
        anchor_ts=t0_anchor,
    )
    rk_arr = rk_series.to_numpy(dtype=float)

    preds_df = pd.DataFrame(index=feat_df.index)
    preds_df["pioggia_totale_mm"] = sorted_df["pioggia_totale_mm"].values
    preds_df["api_decay"] = feat_df["api_decay"].round(2).values
    preds_df["saturazione_pct"] = sat_series.values
    preds_df["runoff_k"] = rk_series.round(3).values
    if "source" in sorted_df.columns:
        preds_df["source"] = sorted_df["source"].values

    peaks_summary: Dict[str, dict] = {}
    X = feat_df[FEATURE_COLS].fillna(0.0).to_numpy(dtype=float)

    X_zero = np.zeros((1, len(FEATURE_COLS)), dtype=float)
    fc_indices = feat_df.index[fc_mask]
    future_rain_mm = (
        float(sorted_df.loc[fc_mask, "pioggia_totale_mm"].fillna(0.0).sum())
        if fc_mask.any()
        else 0.0
    )

    for st, m_info in bundle["models"].items():
        if m_info["mode"] == "ml_ensemble":
            raw_pred = 0.45 * m_info["ridge"].predict(X) + 0.55 * m_info["rf"].predict(X)
            zero_base = float(
                0.45 * m_info["ridge"].predict(X_zero)[0] + 0.55 * m_info["rf"].predict(X_zero)[0]
            )
        else:
             zero_base = float(m_info.get("base_level_m", 0.5))
             raw_pred = _fallback_predict(feat_df, zero_base)

        # Segnale di piena puro sopra il livello base a pioggia zero, modulato ora per ora da runoff_k(t)
        signal = np.maximum(0.0, raw_pred - zero_base)
        scaled_signal = signal * rk_arr
        pure_model_curve = np.where(raw_pred >= zero_base, zero_base + scaled_signal, raw_pred)
        series_pred = pd.Series(pure_model_curve, index=feat_df.index, dtype=float)

        if len(fc_indices) > 0:
            t0 = fc_indices[0]
            has_obs_t0 = bool(current_levels and st in current_levels and current_levels[st] is not None)
            if has_obs_t0:
                obs_t0 = float(current_levels[st])
                scale_ref = 0.45 if st == "Casola Valsenio" else 1.20
                alpha = np.clip(scaled_signal / scale_ref, 0.0, 1.0)
                base_curve = (1.0 - alpha) * obs_t0 + alpha * zero_base
                target_arr = base_curve + scaled_signal
                target_s = pd.Series(target_arr, index=feat_df.index, dtype=float)

                err_t0 = obs_t0 - float(target_s.loc[t0])
                # Se non è prevista pioggia (< 1 mm) e il fiume è già più basso del modello,
                # impedisci qualsiasi risalita artificiale verso code di pioggia passata
                if future_rain_mm < 1.0 and err_t0 < 0.0:
                    anchored_arr = np.full(len(feat_df), obs_t0, dtype=float)
                else:
                    # Tau asimmetrico: 4h per riassorbire il ritardo di corrivazione (obs < modello),
                    # 12h per conservare un livello reale già più alto del modello (obs > modello)
                    tau_h = 4.0 if err_t0 < 0.0 else 12.0
                    dt_h = np.maximum(0.0, (feat_df.index - t0).total_seconds() / 3600.0)
                    anchored_arr = target_arr + err_t0 * np.exp(-dt_h / tau_h)
                    min_phys = min(obs_t0, float(m_info.get("min_level_m", obs_t0)))
                    anchored_arr = np.maximum(anchored_arr, min_phys)

                series_pred = pd.Series(
                    np.where(feat_df.index >= t0, anchored_arr, series_pred.to_numpy()),
                    index=feat_df.index,
                    dtype=float,
                )

        preds_df[f"{st}_livello_m"] = series_pred.round(3)

        fc_slice = series_pred[fc_mask] if fc_mask.any() else series_pred
        pk_time = fc_slice.idxmax()
        pk_val = float(fc_slice.loc[pk_time])
        sat_at_pk = float(sat_series.loc[pk_time])
        sat_max = float(sat_series.max())
        rk_at_pk = float(rk_series.loc[pk_time])
        peaks_summary[st] = {
            "peak_level_m": round(pk_val, 2),
            "peak_time_utc": pk_time,
            "mode": m_info["mode"],
            "soil_saturation_pct": None if soil_saturation_pct is None else round(float(soil_saturation_pct), 1),
            "peak_saturation_pct": round(sat_at_pk, 1),
            "max_saturation_pct": round(sat_max, 1),
            "runoff_factor": round(rk_at_pk, 3),
        }

    return preds_df, peaks_summary


def to_propagation_inputs(
    peaks_summary: Dict[str, dict],
    stations: Sequence[str] = ("Tebano",),
) -> Dict[str, dict]:
    """
    Converte le stime di picco a monte nel formato `observed_inputs` richiesto da
    `propagazione_picchi.propagate_peaks(prop_model, observed_inputs)`.
    """
    obs_inputs: Dict[str, dict] = {}
    for st in stations:
        info = peaks_summary.get(st)
        if info and info.get("peak_level_m") is not None and info.get("peak_time_utc") is not None:
            obs_inputs[st] = {
                "level_m": float(info["peak_level_m"]),
                "time": pd.Timestamp(info["peak_time_utc"]),
            }
    return obs_inputs


def build_all_station_curves(
    upstream_curve: pd.DataFrame,
    downstream_table: Sequence[dict],
    prop_model: dict,
    driver_station: str = "Tebano",
) -> pd.DataFrame:
    """
    Estende `upstream_curve` calcolando le curve orarie stimate (`{stazione}_livello_m`)
    per tutte le stazioni dell'asta del Senio (da Casola Valsenio ad Alfonsine) traslando
    la forma d'onda di `driver_station` secondo i tempi di propagazione storici (`lag_hours`)
    e raccordandola tra il livello osservato attuale e il picco propagato.
    """
    out = upstream_curve.copy()
    drv_col = f"{driver_station}_livello_m"
    if out.empty or drv_col not in out.columns:
        return out

    drv_series = out[drv_col].astype(float)
    relations_drv = prop_model.get("relations", {}).get(driver_station, {})

    for row in downstream_table:
        st_name = row.get("stazione")
        if not st_name:
            continue
        col_name = f"{st_name}_livello_m"
        if col_name in out.columns:
            continue

        st_pk = row.get("livello_m")
        obs_lvl = row.get("livello_osservato_m")
        if st_pk is None:
            continue
        st_pk_f = float(st_pk)

        rel = relations_drv.get(st_name, {})
        lag_steps = max(0, int(round(float(rel.get("lag_hours", 0.0)))))

        if lag_steps > 0:
            shifted = drv_series.shift(lag_steps).fillna(float(drv_series.iloc[0]))
        else:
            shifted = drv_series.copy()

        s_min = float(shifted.min())
        s_max = float(shifted.max())
        obs_f = float(obs_lvl) if obs_lvl is not None else None

        if (s_max - s_min) < 0.03 or (obs_f is not None and abs(st_pk_f - obs_f) < 0.03):
            out[col_name] = round(st_pk_f, 3)
        else:
            st_base = obs_f if obs_f is not None else max(0.0, st_pk_f - (s_max - s_min))
            if st_pk_f < st_base:
                st_base = st_pk_f
            shape_u = np.clip((shifted - s_min) / (s_max - s_min), 0.0, 1.0)
            out[col_name] = (st_base + shape_u * (st_pk_f - st_base)).round(3)

    return out


def forecast_and_propagate(
    rainfall_df: pd.DataFrame,
    bundle: Optional[dict] = None,
    prop_model: Optional[dict] = None,
    current_levels: Optional[Dict[str, float]] = None,
    driver_stations: Sequence[str] = ("Tebano",),
) -> Tuple[pd.DataFrame, Dict[str, dict], List[dict]]:
    """
    Pipeline completa: pioggia areale -> livelli/picchi a monte -> propagazione a valle.
    """
    preds_df, peaks_summary = predict_upstream_levels(
        rainfall_df,
        bundle=bundle,
        current_levels=current_levels,
    )
    if prop_model is None:
        prop_model = load_propagation_model()
    obs_inputs = to_propagation_inputs(peaks_summary, stations=driver_stations)
    downstream_table = propagate_peaks(prop_model, obs_inputs)
    return preds_df, peaks_summary, downstream_table


def main() -> None:
    aligned, ev_report = build_historical_rainfall_level_dataset(use_cache=True)
    print("Report allineamento eventi:")
    for ev, info in ev_report.items():
        print(f"  - {ev}: {info}")
    bundle, metrics = train_rainfall_level_models(aligned, save_artifacts=True)
    print("Metriche addestramento:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
