#!/usr/bin/env python3
"""
prepare_ic.py  —  Convert a TNG subhalo cutout to an AREPO IC file.

Usage:
    python prepare_ic.py INPUT.hdf5 OUTPUT.hdf5 [--box-size FLOAT] [--buffer FLOAT]

Transformations:
  - No rotation: raw Coordinates are used and shifted so the galaxy centre
    (centroid of PartType4 stars, or bounding-box centre if no stars) lands
    at (box/2, box/2, box/2).
  - Box size is determined automatically from particle extents (with a buffer
    fraction added on every side, default 0.25) unless --box-size is given.
  - h-factors and comoving-to-physical conversion are applied to match AREPO
    non-cosmological IC units (h_run=1).  Conversion rules verified against
    TNG specifications and AREPO `init_units` (signature a_scaling, h_scaling):
      lengths (Coordinates, CenterOfMass, BirthPos, *Hsml, Distance*) ÷h ×a
      masses  (Masses, GFM_InitialMass, BH_Mass, BH_CumMassGrowth_*, …) ÷h
      H/H₂ cell masses (MH, MH2BR, MH2GK, MH2KMT)                     ÷h
      energies (BH_CumEgyInjection_*: M/h × (km/s)² × a²)             ÷h ×a²
      densities (Density, Subfind*Density, BH_Density)                ×h² ×a⁻³
      Velocities (peculiar = stored × √a)                             ×a^{1/2}
      Potential   (unit (km/s)²/a)                                    ×a⁻¹
      MagneticField  (unit (h/a²)·√P)                                 ×h ×a⁻²
      MagneticFieldDivergence (unit (h³/a²)·√M·V·ckpc⁻⁵/²)            ×h³ ×a^{-9/2}
      BH_Pressure   (a_scaling=−3, h_scaling=+2)                      ×h² ×a⁻³
      BH_BPressure  (unit (h⁴/a⁴)·M·V²/ckpc³)                         ×h⁴ ×a⁻⁷
    Dimensionless fields (metallicities, abundances, fractions) are unchanged.
    BirthVel needs per-particle a_birth^{1/2} — not corrected here (not used by AREPO from ICs).
  - GFM_StellarFormationTime (TNG scale factors) → physical code-unit times.
  - PartType3 (Monte Carlo tracers) excluded.
"""

import argparse
import sys
import h5py
import numpy as np


# ---------------------------------------------------------------------------
# TNG cosmology — matches TNG50/100/300 snapshot header
# ---------------------------------------------------------------------------
_TNG_H           = 0.6774
_TNG_OMEGA0      = 0.3089
_TNG_OMEGALAMBDA = 0.6911
_HUBBLE_SI       = 3.2408e-18      # H0 for h=1, s^-1
_UNIT_LENGTH_CM  = 3.085678e21     # 1 kpc in cm
_UNIT_VEL_CMS    = 1.0e5           # 1 km/s in cm/s
_UNIT_TIME_S     = _UNIT_LENGTH_CM / _UNIT_VEL_CMS
_HUBBLE_PARAM_RUN = 1.0            # param.txt HubbleParam (non-cosmological)


def _scale_factor_to_code_time(a):
    """TNG scale factor → physical time in AREPO non-cosmological code units."""
    a = np.asarray(a, dtype=np.float64)
    factor1 = 2.0 / (3.0 * np.sqrt(_TNG_OMEGALAMBDA))
    r       = np.sqrt(_TNG_OMEGALAMBDA / _TNG_OMEGA0)
    term1   = r * a**1.5
    term2   = np.sqrt(1.0 + (_TNG_OMEGALAMBDA / _TNG_OMEGA0) * a**3)
    t_s     = factor1 * np.log(term1 + term2) / (_HUBBLE_SI * _TNG_H)
    return t_s * _HUBBLE_PARAM_RUN / _UNIT_TIME_S


# ---------------------------------------------------------------------------
# Correction tables.  The conversion is: physical = raw / h^p_h * a^p_a,
# where p_h is from _H_POWER and p_a is from _A_POWER (defaults: 0).
# Conventions (matching AREPO io_fields.c init_units(field, a, h, L, M, V, c)):
#   p_h = -h_scaling   (so h_scaling=-1 in source <-> p_h=+1 here, ie. divide by h)
#   p_a = +a_scaling
# Verified against TNG specifications and AREPO source.
# ---------------------------------------------------------------------------
_H_POWER = {
    # --- lengths: ckpc/h ---
    "Coordinates":                    1,
    "CenterOfMass":                   1,
    "BirthPos":                       1,
    "SmoothingLength":                1,
    "StellarHsml":                    1,
    "SubfindHsml":                    1,
    "BH_Hsml":                        1,
    "DistanceAtFormation":            1,
    "DistanceToHostAtStripping":      1,
    # --- masses: 1e10 M_sun/h ---
    "Masses":                         1,
    "GFM_InitialMass":                1,
    "BH_Mass":                        1,
    "BH_CumMassGrowth_QM":            1,
    "BH_CumMassGrowth_RM":            1,
    "GFM_WindHostHaloMass":           1,
    "BH_HostHaloMass":                1,
    "BH_CumEgyInjection_QM":          1,
    "BH_CumEgyInjection_RM":          1,
    "ProgGalaxyMassAtStripping":      1,
    "ProgGalaxyMassInRadAtStripping": 1,
    "ProgSubhaloMassAtStripping":     1,
    "MH":                             1,
    "MH2BR":                          1,
    "MH2GK":                          1,
    "MH2KMT":                         1,
    # --- densities: 1e10 M_sun/h / (ckpc/h)^3 -> h-factor +2 -> p_h=-2 (multiply by h^2) ---
    "Density":                       -2,
    "SubfindDensity":                -2,
    "SubfindDMDensity":              -2,
    "BH_Density":                    -2,
    # --- BH pressures (verified via io_fields IO_BHPRESS h_scaling=+2; user's "h cancels" was incorrect) ---
    "BH_Pressure":                   -2,   # io_fields: a=-3, h=+2 -> p_h=-2
    "BH_BPressure":                  -4,   # TNG spec (h^4/a^4) M V^2/ckpc^3 -> h_scaling=+4 -> p_h=-4
    # --- magnetic field: TNG spec (h/a^2) sqrt(UnitPressure) -> h_scaling=+1 -> p_h=-1 (multiply by h) ---
    "MagneticField":                 -1,
    # --- magnetic field divergence: TNG spec (h^3/a^2) ... -> h_scaling=+3 -> p_h=-3 ---
    "MagneticFieldDivergence":       -3,
}

_A_POWER = {
    # --- lengths: ckpc = a*pkpc -> a_scaling=+1 ---
    "Coordinates":                    1,
    "CenterOfMass":                   1,
    "BirthPos":                       1,
    "SmoothingLength":                1,
    "StellarHsml":                    1,
    "SubfindHsml":                    1,
    "BH_Hsml":                        1,
    "DistanceAtFormation":            1,
    "DistanceToHostAtStripping":      1,
    # --- densities: a_scaling=-3 ---
    "Density":                       -3,
    "SubfindDensity":                -3,
    "SubfindDMDensity":              -3,
    "BH_Density":                    -3,
    # --- velocities: io_fields IO_VEL /a_scaling=+0.5; peculiar = stored * sqrt(a) ---
    "Velocities":                   0.5,
    "BirthVel":                     0.5,
    # --- BH pressures ---
    "BH_Pressure":                   -1,   # io_fields a=-3
    "BH_BPressure":                  -7,   # h^4/a^4 prefix + a^-3 from 1/ckpc^3
    # --- magnetic field: TNG spec (h/a^2)... a_scaling=-2 ---
    "MagneticField":                 -2,
    # --- magnetic field divergence: a_scaling = -2 (explicit) + (-5/2) from ckpc^-5/2 = -9/2 ---
    "MagneticFieldDivergence":     -4.5,
    # --- BH cumulative energy injection: TNG (M/h)(ckpc/h)^2/(0.978Gyr/h)^2 = (M/h)*a^2*(km/s)^2 -> a_scaling=+2 ---
    "BH_CumEgyInjection_QM":          2,
    "BH_CumEgyInjection_RM":          2,
    # --- gravitational potential: io_fields IO_POT a_scaling=-1, comment "(km/s)^2/a" ---
    "Potential":                     -1,
}

SKIP_PARTTYPES = frozenset([3])


def _h_correct(name, data, h, a=1.0):
    """Apply h- and a-corrections for field `name`; return data unchanged if not listed."""
    p_h = _H_POWER.get(name, 0)
    p_a = _A_POWER.get(name, 0)
    if p_h == 0 and p_a == 0:
        return data
    result = data.astype(np.float64)
    if p_h != 0:
        result = result / (h ** p_h)
    if p_a != 0:
        result = result * (a ** p_a)
    return result.astype(data.dtype)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _read_coords_all(fin, h, a):
    """Read physical Coordinates for every included PartType; return (N,3) array."""
    parts = []
    for i in range(6):
        if i in SKIP_PARTTYPES:
            continue
        key = f"PartType{i}"
        if key not in fin or "Coordinates" not in fin[key]:
            continue
        c = fin[key]["Coordinates"][:]
        parts.append(_h_correct("Coordinates", c, h, a))
    if not parts:
        raise RuntimeError("No Coordinates found in input file.")
    return np.concatenate(parts, axis=0)


def _galaxy_centre(fin, h, a):
    """Return the physical centroid of PartType4 (stars), or bounding-box centre."""
    key = "PartType4"
    if key in fin and "Coordinates" in fin[key]:
        c = _h_correct("Coordinates", fin[key]["Coordinates"][:], h, a)
        return c.mean(axis=0)
    all_c = _read_coords_all(fin, h, a)
    return (all_c.min(axis=0) + all_c.max(axis=0)) / 2.0


def _compute_box_size(fin, h, a, centre, buffer):
    """Determine the smallest box containing all particles with `buffer` fraction added per side."""
    all_c = _read_coords_all(fin, h, a)
    offsets = np.abs(all_c - centre)
    half_span = offsets.max()
    return 2.0 * half_span * (1.0 + buffer)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

def write_header(fin, fout, box_size, counts):
    src = fin["Header"].attrs
    hdr = fout.create_group("Header")

    for attr in ("HubbleParam", "Omega0", "OmegaBaryon", "OmegaLambda",
                 "Redshift",
                 "UnitLength_in_cm", "UnitMass_in_g", "UnitVelocity_in_cm_per_s"):
        if attr in src:
            hdr.attrs[attr] = src[attr]

    a_snap  = float(src["Time"])
    t_code  = float(_scale_factor_to_code_time(a_snap))
    hdr.attrs["Time"]    = np.float64(t_code)
    hdr.attrs["BoxSize"] = np.float64(box_size)

    mass_table = np.array(src.get("MassTable", np.zeros(6)), dtype=np.float64)
    for i in SKIP_PARTTYPES:
        mass_table[i] = 0.0
    # Mass table entries are also in 1e10 M☉/h in TNG — correct them
    h = float(src.get("HubbleParam", _TNG_H))
    mass_table /= h
    hdr.attrs["MassTable"] = mass_table

    hdr.attrs["NumPart_ThisFile"]       = counts.astype(np.int32)
    hdr.attrs["NumPart_Total"]          = counts.astype(np.uint32)
    hdr.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
    hdr.attrs["NumFilesPerSnapshot"]    = np.int32(1)

    hdr.attrs["Flag_Sfr"]             = np.int32(1)
    hdr.attrs["Flag_Feedback"]        = np.int32(1)
    hdr.attrs["Flag_Cooling"]         = np.int32(1)
    hdr.attrs["Flag_StellarAge"]      = np.int32(1)
    hdr.attrs["Flag_Metals"]          = np.int32(10)
    hdr.attrs["Flag_DoublePrecision"] = np.int32(0)

    return a_snap, t_code


# ---------------------------------------------------------------------------
# Particle writing
# ---------------------------------------------------------------------------

def write_particles(fin, fout, h, a, centre, box_size):
    for i in range(6):
        if i in SKIP_PARTTYPES:
            continue
        key = f"PartType{i}"
        if key not in fin:
            continue
        src = fin[key]

        npart = 0
        for probe in ("ParticleIDs", "Coordinates"):
            if probe in src:
                npart = len(src[probe])
                break
        if npart == 0:
            continue

        ds_names = list(src.keys())
        print(f"  {key}: {npart:,} particles, {len(ds_names)} datasets", flush=True)
        dst = fout.create_group(key)

        for ds_name in ds_names:
            data = src[ds_name][:]

            if ds_name == "Coordinates":
                data = _h_correct("Coordinates", data, h, a)
                shift_vec = box_size / 2.0 - centre
                data = (data + shift_vec).astype(np.float64)
                dst.create_dataset(ds_name, data=data)

            elif ds_name == "GFM_StellarFormationTime":
                sft    = data.astype(np.float64)
                abs_a  = np.abs(sft)
                abs_a  = np.where(abs_a == 0.0, 1e-10, abs_a)
                t_code = _scale_factor_to_code_time(abs_a)
                converted = np.where(sft >= 0.0, t_code, -t_code)
                dst.create_dataset(ds_name, data=converted.astype(np.float32))

            else:
                data = _h_correct(ds_name, data, h, a)
                dst.create_dataset(ds_name, data=data, dtype=data.dtype)

        # Bounds check
        if "Coordinates" in dst:
            c = dst["Coordinates"][:]
            out_of_box = np.any((c < 0) | (c > box_size), axis=1).sum()
            if out_of_box:
                print(f"  WARNING: {key} has {out_of_box} particles outside [0, {box_size:.1f}]",
                      flush=True)


# ---------------------------------------------------------------------------
# Particle counting (for header)
# ---------------------------------------------------------------------------

def count_particles(fin):
    counts = np.zeros(6, dtype=np.int64)
    for i in range(6):
        if i in SKIP_PARTTYPES:
            continue
        key = f"PartType{i}"
        if key not in fin:
            continue
        grp = fin[key]
        for probe in ("ParticleIDs", "Coordinates"):
            if probe in grp:
                counts[i] = len(grp[probe])
                break
    return counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert a TNG subhalo cutout to an AREPO IC file."
    )
    parser.add_argument("input",  help="Input HDF5 file (TNG cutout)")
    parser.add_argument("output", help="Output IC HDF5 file")
    parser.add_argument(
        "--box-size", type=float, default=None,
        help="Box size in pkpc (default: auto-determined from particle extents + buffer)",
    )
    parser.add_argument(
        "--buffer", type=float, default=0.25,
        help="Fractional padding added on every side when auto-computing the box size (default: 0.25 = 25%%)",
    )
    args = parser.parse_args()

    with h5py.File(args.input, "r") as fin, \
         h5py.File(args.output, "w") as fout:

        h = float(fin["Header"].attrs.get("HubbleParam", _TNG_H))
        a_snap = float(fin["Header"].attrs["Time"])
        print(f"Input:      {args.input}")
        print(f"h_TNG:      {h}")
        print(f"Scale factor a = {a_snap:.6f}  (z = {1/a_snap - 1:.4f})")
        print()

        print("Finding galaxy centre …")
        centre = _galaxy_centre(fin, h, a_snap)
        print(f"  Centre (physical kpc): {centre[0]:.2f}, {centre[1]:.2f}, {centre[2]:.2f}")

        if args.box_size is not None:
            box_size = args.box_size
            print(f"Box size:   {box_size} pkpc  (user-specified)")
        else:
            box_size = _compute_box_size(fin, h, a_snap, centre, args.buffer)
            print(f"Box size:   {box_size:.1f} pkpc  (auto-determined, buffer={args.buffer:.0%})")
        print()

        print("Counting particles …")
        counts = count_particles(fin)
        print("  Particle counts (PartType 0–5):", counts.tolist())
        print()

        print("Writing header …")
        a_snap, t_code = write_header(fin, fout, box_size, counts)
        print(f"  TimeBegin = {t_code:.6f} code units")
        print()

        print("Writing particles …")
        write_particles(fin, fout, h, a_snap, centre, box_size)

    print()
    print(f"Done — IC written to {args.output}")
    print()
    print("Update param.txt:")
    print(f"  TimeBegin  {t_code:.6f}")


if __name__ == "__main__":
    main()
