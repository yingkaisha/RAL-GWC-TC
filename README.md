# High-resolution AI Downscaling of Atlantic Hurricanes With Generative Ensembles

Yingkai Sha<sup>a</sup>, Talea L. Mayo<sup>b</sup>, Ethan D. Gutmann<sup>a</sup>, Lulin Xue<sup>a</sup>, Andrew Newman<sup>a</sup>

<sup>a</sup>NSF National Center for Atmospheric Research, Boulder, Colorado, USA

<sup>b</sup>Department of  Mathematics, Emory University, Atlanta, Georgia, USA

## Abstract

This study presents an AI-based dynamical downscaling system for Tropical Cyclones (TCs). The system incorporates an AI-based limited-area model that downscales 3-hourly low-resolution boundary forcings into hourly high-resolution fields autoregressively, and a diffusion model that converts the outputs into ensembles of hazard-relevant variables. The system is trained on the aggregated CONUS404 data with ERA5 forcings, and is evaluated on 20 TCs in 2020--2024. Verification shows stable downscaling performance across Atlantic hurricane seasons, with energy spectra following the CONUS404 reference well. The system is also verified to produce skillful TC-relevant weather extremes, improved over a diffusion model baseline. The system generalizes well to forcing data from other models (GDAS/FNL) and can produce detailed eyewall, rainband, and landfall structures in TC case studies. The study provides a good example of how AI-based dynamical downscaling systems can be designed to resolve small-scale extreme weather events.

## Introduction

A repository based on [MILES-CREDIT](https://miles-credit.readthedocs.io/en/latest/) (`credit` package, version 2025.3.0) for the RAL GWC TC downscaling.

### Installation
* For NSF NCAR users: Log in to Derecho, run `create_derecho_env.sh` — creates the conda env (Python 3.11), installs the
  Derecho MPI-enabled PyTorch wheels, then `pip install -e .`.
* Other users: MILES-CREDIT [documentation](https://miles-credit.readthedocs.io/en/latest/)

## Resources

* NSF NCAR Research Data Archive, [ERA5 Reanalysis (0.25 Degree Latitude-Longitude Grid)](https://rda.ucar.edu/datasets/d633000/)

* Google Research, Analysis-Ready, Cloud Optimized (ARCO) ERA5 [[link](https://cloud.google.com/storage/docs/public-datasets/era5)]

* Four-kilometer long-term regional hydroclimate reanalysis over the conterminous United States (CONUS404) [[link](https://doi.org/10.5066/P9PHPK4F)]

* NCEP GDAS/FNL 0.25 Degree Global Tropospheric Analyses [[link](https://data.ucar.edu/dataset/ncep-gdas-fnl-0-25-degree-global-tropospheric-analyses-and-forecast-grids)]

* HURDAT2 [[link](https://www.aoml.noaa.gov/hrd/hurdat/Data_Storm.html)]

## Acknowledgement

This material is based upon work supported by the National Science Foundation (NSF) National Center for Atmospheric Research (NCAR), which is a major facility sponsored by the U.S. National Science Foundation under Cooperative Agreement No. 1852977. 
Y. Sha and T. Mayo are also supported by the EdEC Faculty Innovator Program No. 1755088.
The authors acknowledge high-performance computing support from Derecho and Casper provided by the Computational and Information Systems Laboratory, NCAR, and sponsored by the NSF.

