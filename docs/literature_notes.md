# Kilonova (AT2017gfo) Literature & Physics Reference Notes for Antigravity

## 1. Core Literature Summary & BibTeX Keys

### Relativistic Continuum, EATS & EPM ($H_0$)
- **Sneppen et al. (2023a)** (*Nature*, 614, 436; cite key: `Sneppen2023a`):
  - AT2017gfo expanding photosphere method (EPM) distance & $H_0 = 65.6 \pm 3.4\ \mathrm{km\ s^{-1}\ Mpc^{-1}}$ using host galaxy NGC 4993 cosmic redshift $z_{\mathrm{cosmic}} = 0.00986 \pm 0.00049$ (BORG peculiar-velocity correction) and $q_0 = -0.53$.
  - Host galaxy SBF distance reference: $D_{\mathrm{SBF}} \approx 40.7 \pm 2.4\text{--}2.5\ \mathrm{Mpc}$ (Cantiello et al. 2018).
  - GW170817 gravitational-wave standard-siren reference: $D_L \approx 43.8^{+2.9}_{-6.9}\ \mathrm{Mpc}$ (or $40\text{--}47\ \mathrm{Mpc}$).
- **Sneppen et al. (2023b)** (*A&A*, 678, A14; cite key: `Sneppen2023b`):
  - Detailed EPM systematic error analysis on VLT/X-shooter AT2017gfo spectra ($D_L = 44.5 \pm 0.8\ \mathrm{Mpc}$ across early epochs, $H_0 = 67.0 \pm 3.6\ \mathrm{km\ s^{-1}\ Mpc^{-1}}$).
  - Shows that electron-scattering dilution is negligible in heavy-element bound-bound-dominated kilonova atmospheres, and that excluding the $1.0\text{--}1.3\ \mu\mathrm{m}$ emission peak or varying lower wavelength cutoffs ($330\text{--}400\ \mathrm{nm}$) or including/excluding $1.5\ \mu\mathrm{m}$ and $2.0\ \mu\mathrm{m}$ NIR emission features yields consistent distances.
  - Notes X-shooter telluric bands and arm-overlap regions between UVB, VIS, and NIR arms.
- **Sneppen (2023c)** (*ApJ*, 955, 44; cite key: `Sneppen2023c`):
  - Relativistic Doppler boost $\delta(\mu) = [\gamma(1 - \beta\mu)]^{-1}$, aberration, and light-travel-time (LTT) surface-element temperature variation across an expanding photosphere.
  - Emitted comoving temperature cooling power law $T_{\mathrm{emitted}} \propto t^{-0.46\pm 0.05}$; near-cancellation between Doppler boost and cooling time-delay keeps spectral distortion $f(\beta, \lambda)$ small ($\lesssim 1\text{--}2\%$) at mildly relativistic velocities ($v \sim 0.25\text{--}0.30c$).

### Relativistic Sobolev Line Transfer, LTT & Atomic Physics
- **Sobolev (1960)** (cite key: `Sobolev1960`) & **Hutsemekers & Surdej (1990)** (*ApJ*, 361, 367; cite key: `Hutsemekers1990`):
  - Relativistic Sobolev optical depth anisotropy across propagation angle $\mu$ and escape/penetration probabilities ($\beta_1, \beta_3$) for expanding envelopes with geometric dilution factor $W = \frac{1}{2}\left[1 - \sqrt{1 - (R_{\mathrm{phot}}/r)^2}\right]$ (aberrated in relativistic flows).
- **Watson et al. (2019)** (*Nature*, 574, 497; cite key: `Watson2019`):
  - Identification of $\mathrm{Sr\,II}$ ($4d\,^2D \to 5p\,^2P^\circ$) near-infrared triplet ($\lambda_0 = 10036.65,\ 10327.311,\ 10914.887\ \mathrm{\AA}$) in early AT2017gfo spectra.
- **Sneppen et al. (2024a, b, c)** (cite keys: `Sneppen2024a`, `Sneppen2024b`, `Sneppen2024c`):
  - Sub-epoch rapid cooling ($\alpha = -0.77 \pm 0.06$ at $+1.43\ \mathrm{d}$), LTT reverberation delays (~10 hours between blueshifted absorption and redshifted emission), and LTE $\mathrm{Sr\,II}$ recombination-wave onset vs. late-time non-LTE / $\mathrm{He\,I}\ \lambda 10833$ effects.
- **McNeill et al. (2026)** (cite key: `McNeill2026`):
  - Finite speed-of-light / LTT arrival-time delays ($t_{\mathrm{det}} = t_{\mathrm{ph}} + d/c$), power-law Sobolev optical depth profiles, and time-dependent evolution of line profiles and reverberation tails across $+1.4\text{--}+10.4\ \mathrm{d}$.
- **Arya et al. (2026)** (cite key: `Arya2026`) & **Vieira et al. (2023, 2024, 2026)** (cite keys: `Vieira2023`, `Vieira2024`, `Vieira2026`):
  - Non-LTE vs. LTE $\mathrm{Sr\,II}$ and $\mathrm{He\,I}$ line formation, radial stratification, power-law ejecta density stratification ($\rho \propto t^{-3} v^{-n}$), and distinction between photospheric boundary and line-trough kinematics.

## 2. Suggested `references.bib` Entries
```bibtex
@ARTICLE{Sneppen2023a,
   author = {{Sneppen}, A. and {Watson}, D. and {Bauswein}, A. and {Just}, O. and {Kocevski}, D. and {Sim}, S.},
    title = "{Spherical symmetry in the kilonova AT2017gfo/GW170817}",
  journal = {\nat},
     year = 2023,
   volume = 614,
    pages = {436--439},
      doi = {10.1038/s41586-022-05616-x}
}

@ARTICLE{Sneppen2023b,
   author = {{Sneppen}, A. and {Watson}, D. and {Poznanski}, D. and {Just}, O. and {Bauswein}, A. and {Wojtak}, R.},
    title = "{Measuring cosmological distances and the Hubble constant using the expanding photosphere method on kilonovae}",
  journal = {\aap},
     year = 2023,
   volume = 678,
    pages = {A14},
      doi = {10.1051/0004-6361/202346306}
}

@ARTICLE{Sneppen2023c,
   author = {{Sneppen}, A.},
    title = "{Relativistic Corrections to Blackbody Fits of Kilonova Spectra}",
  journal = {\apj},
     year = 2023,
   volume = 955,
    pages = {44},
      doi = {10.3847/1538-4357/acf200}
}

@ARTICLE{Hutsemekers1990,
   author = {{Hutsemekers}, D. and {Surdej}, J.},
    title = "{The Sobolev Approximation in Relativistic Expanding Envelopes}",
  journal = {\apj},
     year = 1990,
   volume = 361,
    pages = {367--375},
      doi = {10.1086/169203}
}

@ARTICLE{Watson2019,
   author = {{Watson}, D. and {Hansen}, C.~J. and {Selsing}, J. and {Koch}, A. and {Malesani}, D.~B. and {Andersen}, A.~C. and {Fynbo}, J.~P.~U. and {Hjorth}, J. and {Levan}, A. and {Limongi}, M. and {Pian}, E. and {Shoemaker}, I.~M. and {Stanford}, S.~A. and {Toft}, S.},
    title = "{Identification of strontium in the merger of two neutron stars}",
  journal = {\nat},
     year = 2019,
   volume = 574,
    pages = {497--500},
      doi = {10.1038/s41586-019-1676-3}
}
```
