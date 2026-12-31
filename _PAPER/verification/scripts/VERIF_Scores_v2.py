"""Verify one hurricane season against CONUS404.

    python VERIF_Scores.py 2022 --max-times 2
    python VERIF_Scores.py 2022

Default output is DATA_ROOT/verification/SI/TC_verification_scores_YEAR.zarr.
Fair CRPS has a separate fair/ subfolder. Test runs add a test_N/ subfolder.
As in the original, rerunning the same configuration replaces its output.

psd and psd_member store E(k) per cycle/km. For a field conversion v' = c*v,
multiply E by 1000*c**2 to express the density per cycle/m in the new units.
For example, PWAT in meters of water converted to kg m^-2 gives a factor of 1e9.
Use wavelength_km from this run when plotting the new spectra.
"""
import argparse
import os
from glob import glob

import numpy as np
import xarray as xr

# ----------------------------------------------------------------------------- config
DATA_ROOT = '/glade/derecho/scratch/ksha/DWC_data/CONUS_domain_TC'
DEFAULT_CRPS = 'standard'

YEARS = [2020, 2021, 2022, 2023, 2024]

VARNAMES = ['WRF_MSLP', 'WRF_PWAT', 'WRF_SP', 'WRF_T2', 'WRF_precip', 'WRF_SPD10']
SPEC_VARNAMES = ['WRF_MSLP', 'WRF_PWAT', 'WRF_SP', 'WRF_T2', 'WRF_precip', 'WRF_SPD10']   # spectra focus (FFT cost)

REGIONS    = ['domain', 'land', 'ocean']
MODELS     = ['era5', 'gdas', 'unet', 'target']         # superset for unified vars
ENS_MODELS = ['era5', 'gdas']                           # carry per-member detail

TIME_DIM = 'time'
EARTH_RADIUS_KM = 6371.0

TIME_BLOCK = 10        # per-variable block read; tune to grid/memory (IO dominates)
RANK_SEED  = 0         # reproducible random tie-breaking for rank histograms

F = np.float32         # stored dtype (halves disk vs float64)


def uv_to_spd(ds):
    ds['WRF_SPD10'] = np.sqrt(ds['WRF_U10'] ** 2 + ds['WRF_V10'] ** 2)
    ds = ds.drop_vars(('WRF_U10', 'WRF_V10'))
    return ds


# ------------------------------------------------------------------- scoring primitives
def ensemble_crps_grid(ens, obs, estimator=DEFAULT_CRPS):
    """Ensemble CRPS per grid point, SI Eq. (15) or original fair estimate.

    ens : (M, ny, nx)   obs : (ny, nx)   ->  (ny, nx)
    O(M log M) sorted identity for the pairwise term.
    """
    M = ens.shape[0]
    term1 = np.abs(ens - obs[None]).mean(axis=0)
    ens_sorted = np.sort(ens, axis=0)
    k = np.arange(1, M + 1).reshape(M, 1, 1)
    w = (2 * k - M - 1)
    pair = (w * ens_sorted).sum(axis=0)          # = 0.5 * sum_{i,j}|x_i-x_j|
    if estimator == 'standard':
        return term1 - pair / (M * M)            # SI Eq. (15)
    if estimator == 'fair' and M > 1:
        return term1 - pair / (M * (M - 1))      # Ferro (2014)
    raise ValueError("Expected 'standard' or 'fair' (fair needs at least two members)")


def fair_crps_grid(ens, obs):
    """Original estimator for callers that use this function directly."""
    return ensemble_crps_grid(ens, obs, 'fair')


def rank_grid(ens, obs, rng):
    """Observation rank among M members, per grid point, in [0, M].
    Random tie-breaking (Hamill 2001) -- essential for precip ties at zero.
    """
    below = (ens < obs[None]).sum(axis=0)
    equal = (ens == obs[None]).sum(axis=0)
    add = np.floor(rng.random(equal.shape) * (equal + 1)).astype(np.int64)
    add = np.minimum(add, equal)
    return below + add


# ------------------------------------------------------------------ spectra primitives
def grid_spacing_km(lat, lon):
    """Median adjacent-cell distances (dx, dy) on the static grid, in km."""
    lat, lon = [np.deg2rad(np.asarray(x, dtype=np.float64).squeeze()) for x in (lat, lon)]
    if lat.ndim != 2 or lat.shape != lon.shape:
        raise ValueError('XLAT and XLONG must be matching 2-D grids')

    def distance(a, b):
        h = np.sin((lat[b] - lat[a]) / 2)**2
        h += np.cos(lat[a]) * np.cos(lat[b]) * np.sin((lon[b] - lon[a]) / 2)**2
        d = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
        return float(np.nanmedian(d))

    dx = distance(np.s_[:, :-1], np.s_[:, 1:])
    dy = distance(np.s_[:-1, :], np.s_[1:, :])
    if not (np.isfinite([dx, dy]).all() and dx > 0 and dy > 0):
        raise ValueError(f'Invalid horizontal grid spacings in km: {dx}, {dy}')
    return dx, dy


def hann2d(ny, nx):
    """SI Eq. (16). Separable Hann window with mean(w_tilde**2) = 1."""
    if min(ny, nx) < 3:
        raise ValueError('A nonzero 2-D Hann window requires at least 3 points per axis')
    w = np.outer(np.hanning(ny), np.hanning(nx))
    return w / np.sqrt(np.mean(w**2))


def make_k_bins(ny, nx, dx, dy):
    """SI Eqs. (17), (19). Use the full 2-D FFT grid, including its corners."""
    ky = np.fft.fftfreq(ny, d=dy)
    kx = np.fft.fftfreq(nx, d=dx)
    kmag = np.sqrt(kx[None, :]**2 + ky[:, None]**2)  # cycles/km
    nb = min(ny, nx) // 2
    edges = np.linspace(0.0, kmag.max(), nb + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Interior edges alone implement [lo, hi), with the final bin closed at
    # k_max. This assigns the corner frequency to the last bin exactly once.
    bin_idx = np.searchsorted(edges[1:-1], kmag.ravel(), side='right')
    return bin_idx, edges, centers


def radial_psd_stack(stack, w2d, bin_idx, dk, *, check=False):
    """SI Eqs. (16)-(19), (S, ny, nx) -> (S, nb), in native field units² km.

    Each member is transformed separately. The SI defines g = v * w_tilde,
    so the spatial mean is retained. An incomplete field has no defined
    full-domain FFT and receives a NaN spectrum, without affecting other members.
    """
    stack = np.asarray(stack)
    if stack.ndim != 3 or stack.shape[1:] != w2d.shape:
        raise ValueError(f'Field shape {stack.shape} incompatible with window {w2d.shape}')
    valid = np.isfinite(stack).all(axis=(-2, -1))
    out = np.full((len(stack), len(dk)), np.nan, dtype=np.float64)
    if not valid.any():
        return out

    g = (stack if valid.all() else stack[valid]) * w2d[None]
    # Eq. (18). The unnormalized transform includes both signs of frequency.
    power = np.abs(np.fft.fft2(g, axes=(-2, -1)))**2 / float(w2d.size)**2
    for i, p in zip(np.flatnonzero(valid), power):
        # Eq. (19). Sum modal power over each annulus, then divide by its width.
        out[i] = np.bincount(bin_idx, weights=p.ravel(), minlength=len(dk)) / dk

    if check:
        np.testing.assert_allclose(
            out[valid] @ dk, np.mean(g**2, axis=(-2, -1)),
            rtol=1e-10, atol=1e-24, err_msg='Spectral integral failed Parseval check')
    return out


# ----------------------------------------------------------------------- block readers
def ens_block(ds, var, sl):
    da = ds[var].transpose('member', TIME_DIM, ...)
    return da.isel({TIME_DIM: sl}).values         # (M, Tb, ny, nx)


def det_block(ds, var, sl):
    da = ds[var].transpose(TIME_DIM, ...)
    return da.isel({TIME_DIM: sl}).values         # (Tb, ny, nx)


# ---------------------------------------------------------------------------- per year
def verify_year(year, *, max_times=None, crps_estimator=DEFAULT_CRPS,
                data_root=DATA_ROOT, out_root=None):
    if max_times is not None and max_times < 1:
        raise ValueError('max_times must be positive')
    if crps_estimator not in ('standard', 'fair'):
        raise ValueError('Unknown CRPS estimator')
    if out_root is None:
        out_root = os.path.join(data_root, 'verification', 'SI')
        if crps_estimator == 'fair':
            out_root = os.path.join(out_root, 'fair')
    if max_times is not None:
        out_root = os.path.join(out_root, f'test_{max_times}')
    out_path = os.path.join(out_root, f'TC_verification_scores_{year}.zarr')
    print(f'[{year}] CRPS={crps_estimator}, output={out_path}', flush=True)
    print(f'[{year}] opening inputs', flush=True)

    ds_static = xr.open_zarr(f'{data_root}/static/C404_TC_static_8km.zarr')
    land = np.squeeze(ds_static['LANDMASK'].values)
    assert land.ndim == 2, f'LANDMASK is not 2D: shape {land.shape}'
    base = np.isfinite(land)
    region_masks = {
        'domain': base,
        'land':   base & (land > 0),
        'ocean':  base & (land == 0),
    }

    ds_target = uv_to_spd(xr.open_zarr(f'{data_root}/C404_CorrDiff/TC_target_{year}.zarr'))
    ds_target['WRF_PWAT'] = ds_target['WRF_PWAT_05']**2
    ds_target['WRF_precip'] = ds_target['WRF_precip_025']**4
    ds_target = ds_target.drop_vars(('WRF_PWAT_05', 'WRF_precip_025', 'WRF_Q_tot_05', 'WRF_T'))
    print(f'target vars {list(ds_target.keys())}')

    ds_unet   = uv_to_spd(xr.open_zarr(f'{data_root}/TC_UNET/TC_UNET_pred_{year}_MSLP.zarr'))
    print(f'unet vars {list(ds_unet.keys())}')

    fn_e5 = sorted(glob(f'{data_root}/TC_pred_corrdiff_final/TC_ERA5_corrdiff_pred_{year}_mem*.zarr'))
    fn_gd = sorted(glob(f'{data_root}/TC_pred_corrdiff_final/TC_GDAS_corrdiff_pred_{year}_mem*.zarr'))
    assert fn_e5, f'no ERA5 members found for {year}'
    assert fn_gd, f'no GDAS members found for {year}'
    ds_era5 = uv_to_spd(xr.concat([xr.open_zarr(f) for f in fn_e5], dim='member'))
    print(f'ds_era5 vars {list(ds_era5.keys())}')

    ds_gdas = uv_to_spd(xr.concat([xr.open_zarr(f) for f in fn_gd], dim='member'))
    print(f'ds_gdas vars {list(ds_gdas.keys())}')


    # --- positional alignment ---
    t_common = ds_target[TIME_DIM].values
    for d in (ds_unet, ds_era5, ds_gdas):
        t_common = np.intersect1d(t_common, d[TIME_DIM].values)
    assert t_common.size > 0, f'no overlapping times for {year}'
    full_time_count = t_common.size
    if max_times is not None:
        t_common = t_common[:max_times]
    ds_target = ds_target.sel({TIME_DIM: t_common})
    ds_unet   = ds_unet.sel({TIME_DIM: t_common})
    ds_era5   = ds_era5.sel({TIME_DIM: t_common})
    ds_gdas   = ds_gdas.sel({TIME_DIM: t_common})

    T = t_common.size
    M = ds_era5.sizes['member']
    assert ds_gdas.sizes['member'] == M, 'ERA5/GDAS member counts differ (shared member dim)'
    print(f'[{year}] T={T} times, M={M} members', flush=True)

    ny, nx = ds_target[VARNAMES[0]].isel({TIME_DIM: 0}).values.shape
    R, V, MD, ME = len(REGIONS), len(VARNAMES), len(MODELS), len(ENS_MODELS)
    midx = {m: i for i, m in enumerate(MODELS)}
    eidx = {m: i for i, m in enumerate(ENS_MODELS)}

    # --- ensemble-level ingredients ---
    abs_err  = np.full((T, R, V, MD), np.nan, dtype=F)
    sq_err   = np.full((T, R, V, MD), np.nan, dtype=F)
    crps     = np.full((T, R, V, MD), np.nan, dtype=F)
    spr_var  = np.full((T, R, V, MD), np.nan, dtype=F)
    rank_h   = np.full((T, R, V, MD, M + 1), np.nan, dtype=F)
    n_valid  = np.zeros((T, R, V), dtype=np.int32)

    # --- per-member ingredients (ensembles only) ---
    abs_err_m = np.full((T, R, V, ME, M), np.nan, dtype=F)   # |member - obs|
    sq_err_m  = np.full((T, R, V, ME, M), np.nan, dtype=F)   # (member - obs)^2

    # --- spectra setup (domain only) ---
    lat = ds_static['XLAT'].values.squeeze()
    lon = ds_static['XLONG'].values.squeeze()
    if lat.shape != (ny, nx) or lon.shape != (ny, nx):
        raise ValueError(f'Static grid does not match target shape {(ny, nx)}')
    dx_km, dy_km = grid_spacing_km(lat, lon)
    w2d = hann2d(ny, nx)
    bin_idx, edges, kcent = make_k_bins(ny, nx, dx_km, dy_km)
    dk = np.diff(edges)
    nb = kcent.size
    print(f'[{year}] dx={dx_km:.6f} km, dy={dy_km:.6f} km, '
          f'{nb} bins, dk={dk[0]:.8g} cycles/km', flush=True)
    SV = len(SPEC_VARNAMES)
    psd        = np.full((T, SV, MD, nb), np.nan, dtype=F)       # member-mean + refs
    psd_member = np.full((T, SV, ME, M, nb), np.nan, dtype=F)    # per-member

    rng = np.random.Generator(np.random.PCG64(RANK_SEED))

    # --- main loop: variable outer (caps memory), time-block inner ---
    for vi, v in enumerate(VARNAMES):
        is_spec = v in SPEC_VARNAMES
        svi = SPEC_VARNAMES.index(v) if is_spec else None
        for start in range(0, T, TIME_BLOCK):
            sl = slice(start, min(start + TIME_BLOCK, T))
            Tb = sl.stop - sl.start
            obs_b = det_block(ds_target, v, sl)       # (Tb,ny,nx)
            un_b  = det_block(ds_unet,   v, sl)
            e5_b  = ens_block(ds_era5,   v, sl)       # (M,Tb,ny,nx)
            gd_b  = ens_block(ds_gdas,   v, sl)

            for j in range(Tb):
                tt = start + j
                obs = obs_b[j]
                un  = un_b[j]
                e5m = e5_b[:, j]                       # (M,ny,nx)
                gdm = gd_b[:, j]
                e5_mean = e5m.mean(axis=0)
                gd_mean = gdm.mean(axis=0)

                # per-member error fields (computed once per timestep/ensemble)
                aem = {'era5': np.abs(e5m - obs[None]), 'gdas': np.abs(gdm - obs[None])}
                sem = {'era5': (e5m - obs[None]) ** 2, 'gdas': (gdm - obs[None]) ** 2}

                # common validity -> all models scored on identical points
                finite = (np.isfinite(obs) & np.isfinite(un)
                          & np.isfinite(e5_mean) & np.isfinite(gd_mean))

                ae = {'era5': np.abs(e5_mean - obs),
                      'gdas': np.abs(gd_mean - obs),
                      'unet': np.abs(un - obs)}
                se = {'era5': (e5_mean - obs) ** 2,
                      'gdas': (gd_mean - obs) ** 2,
                      'unet': (un - obs) ** 2}
                cr = {'era5': ensemble_crps_grid(e5m, obs, crps_estimator),
                      'gdas': ensemble_crps_grid(gdm, obs, crps_estimator),
                      'unet': ae['unet']}              # deterministic CRPS == MAE
                sv = {'era5': e5m.var(axis=0, ddof=1),
                      'gdas': gdm.var(axis=0, ddof=1)}
                rk = {'era5': rank_grid(e5m, obs, rng),
                      'gdas': rank_grid(gdm, obs, rng)}

                for ri, rname in enumerate(REGIONS):
                    mask = region_masks[rname] & finite
                    n = int(mask.sum())
                    n_valid[tt, ri, vi] = n
                    if n == 0:
                        continue
                    mb = mask[None]                    # (1,ny,nx) for member-vectorized means
                    for m in ('era5', 'gdas', 'unet'):
                        mi = midx[m]
                        abs_err[tt, ri, vi, mi] = ae[m][mask].mean()
                        sq_err[tt, ri, vi, mi]  = se[m][mask].mean()
                        crps[tt, ri, vi, mi]    = cr[m][mask].mean()
                    for m in ('era5', 'gdas'):
                        mi, ei = midx[m], eidx[m]
                        spr_var[tt, ri, vi, mi] = sv[m][mask].mean()
                        ranks = rk[m][mask]
                        rank_h[tt, ri, vi, mi, :] = np.bincount(ranks, minlength=M + 1)[:M + 1]
                        # per-member spatial means (vectorized over member)
                        # abs_err_m[tt, ri, vi, ei, :] = (aem[m] * mb).sum(axis=(-2, -1)) / n
                        # sq_err_m[tt, ri, vi, ei, :]  = (sem[m] * mb).sum(axis=(-2, -1)) / n
                        abs_err_m[tt, ri, vi, ei, :] = aem[m][:, mask].mean(axis=1)
                        sq_err_m[tt, ri, vi, ei, :] = sem[m][:, mask].mean(axis=1)
                        
                if is_spec:
                    # Integrate every spectrum in a short test, or the first
                    # timestep of each variable in an unrestricted run.
                    check = max_times is not None or tt == 0
                    sp_e5 = radial_psd_stack(e5m, w2d, bin_idx, dk, check=check)
                    sp_gd = radial_psd_stack(gdm, w2d, bin_idx, dk, check=check)
                    p_un  = radial_psd_stack(un[None], w2d, bin_idx, dk, check=check)[0]
                    p_tg  = radial_psd_stack(obs[None], w2d, bin_idx, dk, check=check)[0]
                    # per-member
                    psd_member[tt, svi, eidx['era5'], :, :] = sp_e5
                    psd_member[tt, svi, eidx['gdas'], :, :] = sp_gd
                    # unified convenience (member-mean + references)
                    psd[tt, svi, midx['era5'], :]   = np.nanmean(sp_e5, axis=0)
                    psd[tt, svi, midx['gdas'], :]   = np.nanmean(sp_gd, axis=0)
                    psd[tt, svi, midx['unet'], :]   = p_un
                    psd[tt, svi, midx['target'], :] = p_tg

        # Each full timestep consumes one float64 tie-break draw per grid cell
        # for each ensemble. Skip omitted times so the next variable starts
        # at the same point in the PCG64 stream as in a full-season run.
        if T < full_time_count:
            rng.bit_generator.advance((full_time_count - T) * ny * nx * ME)
        if is_spec:
            n_missing = (np.isnan(psd_member[:, svi, :, :, 0]).sum()
                         + np.isnan(psd[:, svi, midx['unet'], 0]).sum()
                         + np.isnan(psd[:, svi, midx['target'], 0]).sum())
            if n_missing:
                print(f'[{year}] WARNING: skipped {n_missing} incomplete {v} fields in spectra',
                      flush=True)
            if max_times is not None:
                n_checked = T * (2 * M + 2) - n_missing
                print(f'[{year}] {v}: {n_checked} spectra passed Parseval check', flush=True)
        print(f'[{year}]   done {v}', flush=True)

    # --- assemble single Dataset ---
    wavelength = np.where(kcent > 0, 1.0 / kcent, np.inf)
    ds_out = xr.Dataset(
        data_vars=dict(
            abs_error       =(('time', 'region', 'variable', 'model'), abs_err),
            sq_error        =(('time', 'region', 'variable', 'model'), sq_err),
            crps            =(('time', 'region', 'variable', 'model'), crps),
            spread_var      =(('time', 'region', 'variable', 'model'), spr_var),
            rank_hist       =(('time', 'region', 'variable', 'model', 'rank'), rank_h),
            n_valid         =(('time', 'region', 'variable'), n_valid),
            abs_error_member=(('time', 'region', 'variable', 'ens_model', 'member'), abs_err_m),
            sq_error_member =(('time', 'region', 'variable', 'ens_model', 'member'), sq_err_m),
            psd             =(('time', 'spec_variable', 'model', 'wavenumber'), psd),
            psd_member      =(('time', 'spec_variable', 'ens_model', 'member', 'wavenumber'), psd_member),
        ),
        coords=dict(
            time=t_common,
            region=REGIONS,
            variable=VARNAMES,
            model=MODELS,
            ens_model=ENS_MODELS,
            member=np.arange(M),                                # = sorted mem-file order
            rank=np.arange(M + 1),
            spec_variable=SPEC_VARNAMES,
            wavenumber=kcent,                                   # cycles per km
            wavelength_km=('wavenumber', wavelength),
        ),
    )
    ds_out['wavenumber'].attrs.update(units='cycles/km', long_name='Radial bin center')
    ds_out['wavelength_km'].attrs.update(units='km', long_name='Reciprocal of radial bin center')
    for key in ('psd', 'psd_member'):
        ds_out[key].attrs.update(
            long_name='Radial power spectral density per unit wavenumber',
            units='(native field unit)^2 km',
            integral='sum over wavenumber times dk_cycles_per_km gives mean((v*w_tilde)^2)')
    ds_out = ds_out.chunk({'time': min(200, T)})

    os.makedirs(out_root, exist_ok=True)
    ds_out.to_zarr(out_path, mode='w')
    print(f'[{year}] wrote {out_path}', flush=True)
    return out_path


# --------------------------------------------------------------- downstream aggregation
def collapse_scores(ds, time_sel=None):
    """Collapse the per-timestep ingredient Zarr into finished scores.

    time_sel : None (whole file) or slice/boolean/list of times. Use the SAME ds with
               different time_sel for season vs per-storm. Count-weighted in time.

    Returns finished scores on (region, variable, model[, ...]) plus per-member arrays
    on (..., ens_model, member) for member-skill spread and spectral envelopes.
    """
    d = ds if time_sel is None else ds.sel(time=time_sel)
    M = d.sizes['rank'] - 1
    w = d['n_valid']                                  # (time,region,variable)

    # def tw(x):                                        # time, count-weighted mean
    #     return (x * w).sum('time') / w.sum('time')
    # <---- fix
    def tw(x):
        ok = np.isfinite(x) & (w > 0)
        den = w.where(ok, 0).sum("time")
        num = (x.where(ok, 0) * w).sum("time")
        return num / den.where(den > 0)
        
    mae  = tw(d['abs_error'])
    mse  = tw(d['sq_error'])
    rmse = np.sqrt(mse)
    crps = tw(d['crps'])

    rms_spread = np.sqrt(tw(d['spread_var']))
    spread_skill = np.sqrt(1.0 + 1.0 / M) * rms_spread / rmse

    rh = d['rank_hist'].sum('time')
    rank_hist = rh / rh.sum('rank')

    crpss = 1.0 - crps.sel(model=['era5', 'gdas']) / crps.sel(model='unet')

    # per-member: member-as-forecast skill (use these for inter-member spread, e.g.
    # rmse_member.std('member') or the min/max envelope across members)
    mae_member  = tw(d['abs_error_member'])
    rmse_member = np.sqrt(tw(d['sq_error_member']))

    # spectra: member-mean curve, plus full per-member for the spectral envelope
    psd        = d['psd'].mean('time')
    psd_member = d['psd_member'].mean('time')         # (spec_variable,ens_model,member,wavenumber)

    return xr.Dataset(dict(
        mae=mae, rmse=rmse, crps=crps,
        spread_skill_ratio=spread_skill,
        rank_hist=rank_hist,
        crpss=crpss,
        mae_member=mae_member,
        rmse_member=rmse_member,
        psd=psd,
        psd_member=psd_member,
    ))


def smoke_test(path):
    assert os.path.exists(os.path.join(path, '.zmetadata')), \
        'missing .zmetadata -> interrupted/incomplete write'
    ds = xr.open_zarr(path)
    out = collapse_scores(ds)
    print('--- season collapse (domain) ---')
    print('CRPS:\n', out['crps'].sel(region='domain').to_pandas())
    print('CRPSS vs UNet:\n', out['crpss'].sel(region='domain').to_pandas())
    # show per-member detail is populated: spread of member RMSE for precip
    rm = out['rmse_member'].sel(region='domain', variable='WRF_precip')
    print('precip per-member RMSE (era5) min/mean/max:',
          float(rm.sel(ens_model='era5').min()),
          float(rm.sel(ens_model='era5').mean()),
          float(rm.sel(ens_model='era5').max()))
    return out


def main():
    parser = argparse.ArgumentParser(description='TC verification with SI radial spectra.')
    parser.add_argument('year', type=int, help='verification year')
    parser.add_argument('--max-times', type=int, help='test on the first N common times')
    parser.add_argument('--crps', choices=('standard', 'fair'), default=DEFAULT_CRPS,
                        help='standard: SI Eq. (15), fair: original estimator (default: %(default)s)')
    parser.add_argument('--data-root', default=DATA_ROOT, help='CONUS_domain_TC input root')
    parser.add_argument('--out-root', help='output directory (default: DATA_ROOT/verification/SI)')
    args = parser.parse_args()
    if args.max_times is not None and args.max_times < 1:
        parser.error('--max-times must be positive')
    verify_year(args.year, max_times=args.max_times, crps_estimator=args.crps,
                data_root=args.data_root, out_root=args.out_root)


if __name__ == '__main__':
    main()
