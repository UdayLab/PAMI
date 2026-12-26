"""Benchmark sources. Relative paths refer to the University of Aizu catalog."""

SPACE_SEPARATED_TRANSACTIONS = {
    "Mushroom": "https://fimi.uantwerpen.be/data/mushroom.dat",
    "T40I10D100K": "https://fimi.uantwerpen.be/data/T40I10D100K.dat",
    "Accidents": "https://fimi.uantwerpen.be/data/accidents.dat",
    "Foodmart": "https://www.philippe-fournier-viger.com/spmf/publicdatasets/foodmartFIM.txt",
    "Chainstore": "https://www.philippe-fournier-viger.com/spmf/publicdatasets/chainstoreFIM.txt",
}

CATALOG = {
    "transactional": {
        **SPACE_SEPARATED_TRANSACTIONS,
        "T10I4D100K": "transactionalDatabases/Transactional_T10I4D100K.csv",
        "T20I6D100K": "transactionalDatabases/Transactional_T20I6D100K.csv",
        "Retail": "transactionalDatabases/Transactional_retail.csv",
        "Chess": "transactionalDatabases/Transactional_chess1.csv",
        "BMS-WebView-1": "transactionalDatabases/Transactional_BMS-WebView-1.csv",
        "BMS-WebView-2": "transactionalDatabases/Transactional_BMS-WebView-2.csv",
        "BMS-POS": "transactionalDatabases/Transactional_BMS_POS.csv",
        "PUMSB": "transactionalDatabases/Transactional_pumsb.csv",
        "PUMSB-STAR": "transactionalDatabases/Transactional_pumsb_star.csv",
        "Connect": "transactionalDatabases/Transactional_connect.csv",
        "Kosarak": "transactionalDatabases/Transactional_kosarak.csv",
        "FAA-accidents_merged": "transactionalDatabases/Transactional_FAA_accidentsMerged.csv",
        "FAA-accidents_unmerged": "transactionalDatabases/Transactional_FAA_accidents.csv",
        "Air pollution Japan": "transactionalDatabases/Transactional_pollutionJapan.csv"
    },
    "temporal": {
        "T10I4D100K": "temporalDatabases/Temporal_T10I4D100K.csv",
        "T20I6D100K": "temporalDatabases/Temporal_T20I6D100K.csv",
        "Retail": "temporalDatabases/Temporal_retail.csv",
        "BMS-WebView-1": "temporalDatabases/Temporal_BMS_Webview1.csv",
        "BMS-WebView-2": "temporalDatabases/Temporal_BMS_Webview2.csv",
        "BMS-POS": "temporalDatabases/Temporal_BMS_POS.csv",
        "PUMSB": "temporalDatabases/Temporal_pumsb.csv",
        "PUMSB-STAR": "temporalDatabases/Temporal_pumsb_star.csv",
        "Connect": "temporalDatabases/Temporal_connect.csv",
        "Kosarak": "temporalDatabases/Temporal_kosarak.csv",
        "FAA-accidents_merged": "temporalDatabases/Temporal_FAA_accidentsMerged.csv",
        "FAA-accidents_unmerged": "temporalDatabases/Temporal_FAA_accidentsUnmerged.csv",
        "Air pollution Japan": "temporalDatabases/Temporal_airpollutionJapan.csv"
    },
    "utility": {
        "T10I4D100K": "utilityDatabases/Utility_T10I4D100K.csv",
        "T20I6D100K": "utilityDatabases/Utility_T20I6D100K.csv",
        "Retail": "utilityDatabases/Utility_retail.csv",
        "BMS-WebView-1": "utilityDatabases/Utility_BMS-WebView-1.csv",
        "BMS-WebView-2": "utilityDatabases/Utility_BMS-WebView-2.csv",
        "BMS-POS": "utilityDatabases/Utility_BMS_POS.csv",
        "PUMSB": "utilityDatabases/Utility_pumsb.csv",
        "PUMSB-STAR": "utilityDatabases/Utility_pumsb_star.csv",
        "Connect": "utilityDatabases/Utility_connect.csv",
        "Kosarak": "utilityDatabases/Utility_kosarak.csv",
        "FAA-accidents_merged": "utilityDatabases/Utility_FAA_accidentsMerged.csv"
    },
    "fuzzyTransactional": {
        "japan_minRain1": "fuzzyTransactionalDatabase/FuzzyTransactional_japan_minRain1.csv",
        "modisEVI": "fuzzyTransactionalDatabase/FuzzyTransactional_modisEVI.csv",
        "modisNDVI": "fuzzyTransactionalDatabase/FuzzyTransactional_modisNDVI.csv",
        "modisWildfire": "fuzzyTransactionalDatabase/FuzzyTransactional_modisWildfire.csv",
        "pollution_15": "fuzzyTransactionalDatabase/FuzzyTransactional_pollution_15.csv"
    },
    "fuzzyTemporal": {
        "japan_minRain1": "fuzzyTemporalDatabase/FuzzyTemporal_japan_minRain1.csv",
        "modisEVI": "fuzzyTemporalDatabase/FuzzyTemporal_modisEVI.csv",
        "modisNDVI": "fuzzyTemporalDatabase/FuzzyTemporal_modisNDVI.csv",
        "modisWildfire": "fuzzyTemporalDatabase/FuzzyTemporal_modisWildfire.csv",
        "pollution_15": "fuzzyTemporalDatabase/FuzzyTemporal_pollution_15.csv"
    },
    # Each georeferenced database is a zip archive of the database with its neighbourhood files (the neighbours of
    # every location within 40, 60 and 80 km); datasets.load unpacks it and returns the folder.
    "georeferencedTransactional": {
        "aerosolOpticalDepth": "georeferencedTransactionalDatabase/georeferencedTransactionalaerosolOpticalDepth.zip",
        "globalDrought": "georeferencedTransactionalDatabase/georeferencedTransactionalglobalDrought.zip",
        "japan_minRain1": "georeferencedTransactionalDatabase/georeferencedTransactionaljapan_minRain1.zip",
        "soramame": "georeferencedTransactionalDatabase/georeferencedTransactionalsoramame.zip",
        "vegetationIndex": "georeferencedTransactionalDatabase/georeferencedTransactionalvegetationIndex.zip",
        "wildFire": "georeferencedTransactionalDatabase/georeferencedTransactionalwildFire.zip"
    },
    "georeferencedTemporal": {
        "aerosolOpticalDepth": "georeferencedTemporalDatabase/georeferencedTemporalaerosolOpticalDepth.zip",
        "globalDrought": "georeferencedTemporalDatabase/georeferencedTemporalglobalDrought.zip",
        "japan_minRain1": "georeferencedTemporalDatabase/georeferencedTemporaljapan_minRain1.zip",
        "soramame": "georeferencedTemporalDatabase/georeferencedTemporalsoramame.zip",
        "vegetationIndex": "georeferencedTemporalDatabase/georeferencedTemporalvegetationIndex.zip",
        "wildFire": "georeferencedTemporalDatabase/georeferencedTemporalwildFire.zip"
    },
    "uncertain": {
        "T10I4D100K": "uncertainDatabases/uncertainTransaction_T10I4D100K.csv",
        "Retail": "uncertainDatabases/uncertainTransaction_Retail.csv"
    }
}

# Kind names of earlier releases, kept so that existing code still works: the server folders fuzzyDatabases and
# spatioTemporalDatabases were replaced by fuzzyTransactionalDatabase and georeferencedTemporalDatabase.
KIND_ALIASES = {
    "fuzzy": "fuzzyTransactional",
    "spatiotemporal": "georeferencedTemporal",
}
