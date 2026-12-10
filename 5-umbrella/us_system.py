
import numpy as np
from mrcgmodel import ArbdEngine
from mrcgmodel.polymer import PolymerSection
from mrcgmodel.onck_polymer_model import OnckModel
from mrcgmodel.interactions import HarmonicBond


# ── Sequence & box ────────────────────────────────────────────────────────────
SEQ         = 'GLFG' * 8        # 32-residue peptide
BOX         = 300.0             # Å — large enough to avoid PBC artefacts at max xi
DIMENSIONS  = [BOX, BOX, BOX]

# ── Physics ───────────────────────────────────────────────────────────────────
TEMPERATURE       = 298.15      # K
DEBYE_LENGTH      = 10 / 1.27   # Å — Onck's published 1/1.27 nm calibration point.
                                # Deviating from it makes the model warn and puts you
                                # off the published parameterisation.
ION_CONCENTRATION = 149         # mM — the ionic strength DEBYE_LENGTH corresponds to
ONCK_VERSION      = 1.1         # 1BPA-1.1 (2023)
DECOMP_PERIOD     = 50
SKIN_DEPTH        = 8           # Å

# ── Umbrella restraint ────────────────────────────────────────────────────────
K_ANCHOR   = 100.0   # kcal/mol/Å²  — stiff anchor for polymer A COM at origin
K_UMBRELLA = 0.25    # kcal/mol/Å²  — bias spring on the A–B COM separation.
                     # Chris's rule kBT/((2/3)·Δr)² for Δr=2.29 Å → σ=1.53 Å,
                     # spacing/σ=1.5. Was 1.0, which gave σ=0.77 and buried the signal.
US_RANGE   = (0.0, 80.0)   # Å — bond tabulation range. MUST exceed max xi0 (60 Å);
                           # HarmonicBond defaults to (0,50) and would silently
                           # mistabulate the outer windows.


def _make_polymer(seq, z_offset, seg, chain):
    """Return a PolymerSection for `seq` with beads placed along z + z_offset."""
    n = len(seq)
    z = np.arange(n) * 3.8 * 0.5          # compressed initial coords
    z -= z.mean()                           # centre around 0
    z += z_offset
    coords = np.column_stack([np.zeros(n), np.zeros(n), z])

    p = PolymerSection(
        name           = seq[:4],
        num_monomers   = n,
        monomer_length = 3.8,
        segname        = seg,
        chain          = chain,
    )
    p.set_splines(np.linspace(0, 1, n), coords)
    return p


def build_window(xi0: float, gpu: int = 0, dry_run: bool = True,
                 num_steps: float = 2.5e7, output_period: float = 1e4,
                 directory: str = "windows"):
    """
    Build and (optionally) run one umbrella window.

    Parameters
    ----------
    xi0 : float
        Target separation (Å) between the COMs of the two polymers along z.
    gpu : int
        GPU index passed to ArbdEngine.
    dry_run : bool
        If True, write all input files but do not execute ARBD.
    num_steps : float
        Number of BD steps.
    output_period : float
        Steps between trajectory frames.
    directory : str or None
        Output directory.  Defaults to ``us_window_{xi0:.1f}`` if None.

    Returns
    -------
    str
        The output directory used.
    """
    if directory is None:
        directory = f'us_window_{xi0:.1f}'

    # ── Polymers ──────────────────────────────────────────────────────────────
    poly_A = _make_polymer(SEQ, z_offset=0.0,  seg='A001', chain='A')
    poly_B = _make_polymer(SEQ, z_offset=xi0,  seg='B001', chain='B')

    model = OnckModel(
        [poly_A, poly_B],
        [SEQ, SEQ],
        debye_length        = DEBYE_LENGTH,
        temperature         = TEMPERATURE,
        damping_coefficient = 100,            # production value
        version             = ONCK_VERSION,
        decomp_period       = DECOMP_PERIOD,
        pairlist_distance   = 50 + SKIN_DEPTH,
        dimensions          = DIMENSIONS,
    )

    # ── GroupSites ────────────────────────────────────────────────────────────
    # Particles are ordered: all beads of poly_A first, then poly_B.
    n_beads = len(SEQ)
    all_particles = list(model)             # flat iterator over PointParticles

    particles_A = all_particles[:n_beads]
    particles_B = all_particles[n_beads: 2 * n_beads]

    # add_group_site(particles) → GroupSite; restraint added on the returned object
    gs_A = model.add_group_site(particles_A)
    gs_B = model.add_group_site(particles_B)

    # Anchor polymer A COM at origin (fixes the origin only; B stays free to orbit)
    gs_A.add_restraint((K_ANCHOR, [0.0, 0.0, 0.0]))

    # Bias the A–B COM *separation* to xi0. A distance bond -- not a Cartesian
    # restraint -- so the bias is a function of r alone and the full 4pi solid
    # angle is sampled. Both are required for the radial PMF to be recoverable.
    model.add_bond(gs_A, gs_B,
                   HarmonicBond(K_UMBRELLA, float(xi0), range_=US_RANGE))

    # ── Engine ────────────────────────────────────────────────────────────────
    engine = ArbdEngine(
        integrator    = 'Langevin',
        num_steps     = num_steps,
        output_period = output_period,
        gpu           = gpu,
    )

    engine.simulate(
        model,
        output_name = f'us_{xi0:.1f}',
        directory   = directory,
        dry_run     = dry_run,
    )

    return directory
