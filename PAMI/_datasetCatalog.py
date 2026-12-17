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
    "fuzzy": {
        "T10I4D100K": "fuzzyDatabases/Fuzzy_T10I4D100K.csv",
        "T20I6D100K": "fuzzyDatabases/Fuzzy_T20I6D100K.csv",
        "Retail": "fuzzyDatabases/Fuzzy_retail.csv",
        "BMS-POS": "fuzzyDatabases/Fuzzy_BMS_POS.csv",
        "PUMSB": "fuzzyDatabases/Fuzzy_pumsb.csv",
        "PUMSB-STAR": "fuzzyDatabases/Fuzzy_pumsb_star.csv",
        "Connect": "fuzzyDatabases/Fuzzy_connect.csv",
        "Kosarak": "fuzzyDatabases/Fuzzy_kosarak.csv",
        "FAA-accidents_merged": "fuzzyDatabases/Fuzzy_FAA_accidentsMerged.csv",
        "FAA-accidents_unmerged": "fuzzyDatabases/Fuzzy_FAA_accidentsUnMerged.csv",
        "Air pollution Japan": "fuzzyDatabases/Fuzzy_AirPollutionJapan.csv"
    },
    "spatiotemporal": {
        "T10I4D100K": "spatioTemporalDatabases/spatiotemporal_T10I4D100K.csv",
        "T20I6D100K": "spatioTemporalDatabases/spatiotemporal_T20I6D100K.csv",
        "Retail": "spatioTemporalDatabases/spatiotemporal_retail.csv",
        "BMS-WebView-1": "spatioTemporalDatabases/spatiotemporal_BMS-WebView-1.csv",
        "BMS-WebView-2": "spatioTemporalDatabases/spatiotemporal_BMS-WebView-2.csv",
        "BMS-POS": "spatioTemporalDatabases/spatiotemporal_BMS_POS.csv",
        "PUMSB": "spatioTemporalDatabases/spatiotemporal_pumsb.csv",
        "PUMSB-STAR": "spatioTemporalDatabases/spatiotemporal_pumsb_star.csv",
        "Connect": "spatioTemporalDatabases/spatiotemporal_connect.csv",
        "Kosarak": "spatioTemporalDatabases/spatiotemporal_kosarak.csv",
        "FAA-accidents_merged": "spatioTemporalDatabases/spatiotemporal_FAA_accidentsMerged.csv",
        "FAA-accidents_unmerged": "spatioTemporalDatabases/spatiotemporal_FAA_accidents.csv",
        "Air pollution Japan": "spatioTemporalDatabases/spatiotemporal_pollutionJapan.csv"
    },
    "uncertain": {
        "T10I4D100K": "uncertainDatabases/uncertainTransaction_T10I4D100K.csv",
        "Retail": "uncertainDatabases/uncertainTransaction_Retail.csv"
    }
}
