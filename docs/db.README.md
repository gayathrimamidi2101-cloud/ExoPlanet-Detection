# KOI table (cumulative)

## Introduction
- The following table lists all of the data columns in the Kepler Objects of Interest table (cumulative)
- For more information: [Click here](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html)
- For the Q1-6 delivery (Batalha et al., 2013) some values entered as 99 or -99 in the tables to indicate issues with processing have been entered as NULLS in the Kepler planet candidate table to allow better sorting and filtering. 
- The Q1-6 table also includes the corresponding false positive list from MAST. The number of significant digits displayed for each parameter is the same for all KOI deliveries. Given the different input data and analysis methods used for different deliveries, users are advised to use the uncertainties to understand the significance of a given parameter value.

## Column definition
- kepid: Kepler Identification or KepID	Target identification number, as listed in the Kepler Input Catalog (KIC).
- kepoi_name: A number used to identify and track a Kepler Object of Interest (KOI)
- kepler_name: Kepler number name in the form "Kepler-N," plus a lower-case letter, identifying the planet.
- koi_disposition: The category of this KOI from the Exoplanet Archive. Current values are CANDIDATE, FALSE POSITIVE, NOT DISPOSITIONED or CONFIRMED
- koi_vet_status: The vetting status for this KOI delivery. Current possible states are ACTIVE and DONE
- koi_vet_date: Date of the last parameter update for this KOI.
- koi_pdisposition: The pipeline flag that designates the most probable physical explanation of the KOI. Typical values are FALSE POSITIVE, NOT DISPOSITIONED, and CANDIDATE. The value of this flag may change over time as the evaluation of KOIs proceeds to deeper levels of analysis using Kepler time-series pixel and light curve data, or follow-up observations.
- koi_score: A value between 0 and 1 that indicates the confidence in the KOI disposition. For CANDIDATEs, a higher value indicates more confidence in its disposition, while for FALSE POSITIVEs, a higher value indicates less confidence in that disposition
- koi_period: The interval between consecutive planetary transits.
- koi_eccen: Eccentrincity Value
- koi_impact: The sky-projected distance between the center of the stellar disc and the center of the planet disc at conjunction, normalized by the stellar radius.
- koi_duration: The duration of the observed transits. Duration is measured from first contact between the planet and star until last contact.
- koi_depth: The fraction of stellar flux lost at the minimum of the planetary transit.
- koi_prad: The radius of the planet. Planetary radius is the product of the planet star radius ratio and the stellar radius.
- koi_teq: Approximation for the temperature of the planet
- koi_max_sngle_ev: The maximum calculated value of the Single Event Statistic
- koi_max_mult_ev: The maximum calculated value of the Multiple Event Statistic
- koi_count: Number of planet candidates identified in a system.
- koi_num_transits: The number of expected transits or partially-observed transits associated with the planet candidate occurring within the searched light curve.
- koi_model_chisq: The goodness of the transit fit to the data. Within the TCE table, this quantity is the χ2 statistic.
- koi_steff: The photospheric temperature of the star.
- koi_srad: The photospheric radius of the star
- koi_smass: The mass of the star
- koi_kepmag: Kepler-band
- koi_gmag: g'-band mag from KIC
- koi_rmag: r'-band mag from KIC
- koi_jmag: j'-band mag from KIC
- koi_kmag: k'-band mag from KIC
- koi_fwm_stat_sig: 	Indicates whether there is a statistically significant flux-weighted offset between in-transit and out-of-transit images. 100% indicates there is no offset and there is confidence that the transit is on the target star
- koi_fwm_prao: The calculated Right Ascension offset of the transiting or eclipsing object from the KIC location of the target star.
- koi_fwm_pdeco: The calculated Declination offset of the transiting or eclipsing object from the KIC location of the target star.
- koi_dicco_mra: The angular offset in the RA (J2000) direction between the best-fit PRF centroids from the Out-Of-Transit image and the Difference Image by averaging the weighted single-quarter measurements.
- koi_dicco_msky: The angular offset on the plane of the sky between the best-fit PRF centroids from the Out-Of-Transit image and the Difference Image by averaging the weighted single-quarter measurements
- koi_dikco_mra: The angular offset in the RA (J2000) direction between the best-fit PRF centroids from the difference image and the Kepler Input Catalog position by averaging the weighted single-quarter measurements