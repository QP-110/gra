# Phase 3A 汇总

零 API 成本，数值由对应 `summary.json` 复算。已有冻结目录未修改。

## 外部基线对照

|数据集|方法|候选召回|P|R|F1|ReviewRate|缓存命中|墙钟秒|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|dblp_acm_entity_disjoint|BM25_TFIDF_Lexical_GBDT_Platt_no_cache|1.0000|0.9720|0.5876|0.7324|0.0658|0|1.5309|
|dblp_acm_entity_disjoint|BM25_TFIDF_Lexical_GBDT_Platt_cached_union|1.0000|0.9493|0.7401|0.8317|0.0658|31|1.5309|
|dblp_acm_entity_disjoint|TFIDF_Cosine_GBDT_Platt_no_cache|1.0000|0.9720|0.5876|0.7324|0.0658|0|1.5309|
|dblp_acm_entity_disjoint|TFIDF_Cosine_GBDT_Platt_cached_union|1.0000|0.9493|0.7401|0.8317|0.0658|31|1.5309|
|dblp_acm_entity_disjoint|CrossEncoder_local|-|-|-|-|-|-|-|
|dblp_acm_entity_disjoint|Ours_Inductive_Platts_UCB_PairUDF|-|-|-|-|-|-|-|
|paws|BM25_TFIDF_Lexical_GBDT_Platt_no_cache|1.0000|0.0000|0.0000|0.0000|0.4108|0|2.8419|
|paws|BM25_TFIDF_Lexical_GBDT_Platt_cached_union|1.0000|0.3010|0.9488|0.4570|0.4108|2093|2.8419|
|paws|TFIDF_Cosine_GBDT_Platt_no_cache|1.0000|0.0000|0.0000|0.0000|0.4108|0|2.8419|
|paws|TFIDF_Cosine_GBDT_Platt_cached_union|1.0000|0.3010|0.9488|0.4570|0.4108|2093|2.8419|
|paws|CrossEncoder_local|-|-|-|-|-|-|-|
|paws|Ours_Inductive_Platts_UCB_PairUDF|-|-|-|-|-|-|-|

Cross-Encoder 仅使用本地缓存探测，不可用时保留 unavailable 原因。

|数据集|状态|
|---|---|
|dblp_acm_entity_disjoint|No supported cross-encoder was available in the local HuggingFace cache|
|paws|No supported cross-encoder was available in the local HuggingFace cache|

## 精确检索与 ANN 扩展性
原生 hnswlib 可用性：`False`。当前环境缺少 MSVC，回退后端显式标注为 `numpy_hnsw_fallback_exact_query`。

|来源|N|维度|efSearch|后端|构建秒|查询毫秒|峰值 MB|Recall@10|
|---|---:|---:|---:|---|---:|---:|---:|---:|
|pet_test_blind|222|512|32|numpy_hnsw_fallback_exact_query|0.0725|0.0275|1.0444|1.0000|
|pet_test_blind|222|512|64|numpy_hnsw_fallback_exact_query|0.0054|0.0286|0.0160|1.0000|
|pet_test_blind|222|512|128|numpy_hnsw_fallback_exact_query|0.0058|0.0288|0.0160|1.0000|
|dblp_acm_test_blind|220|384|32|numpy_hnsw_fallback_exact_query|0.0047|0.0247|0.0159|1.0000|
|dblp_acm_test_blind|220|384|64|numpy_hnsw_fallback_exact_query|0.0047|0.0218|0.0159|1.0000|
|dblp_acm_test_blind|220|384|128|numpy_hnsw_fallback_exact_query|0.0059|0.0233|0.0158|1.0000|
|paws_test_blind|1500|384|32|numpy_hnsw_fallback_exact_query|0.0440|0.5111|0.0941|1.0000|
|paws_test_blind|1500|384|64|numpy_hnsw_fallback_exact_query|0.0474|0.4806|0.0941|1.0000|
|paws_test_blind|1500|384|128|numpy_hnsw_fallback_exact_query|0.0382|0.4465|0.0940|1.0000|
|synthetic 384D|1000|384|32|numpy_hnsw_fallback_exact_query|0.0267|0.0710|0.0635|1.0000|
|synthetic 384D|1000|384|64|numpy_hnsw_fallback_exact_query|0.0266|0.0747|0.0635|1.0000|
|synthetic 384D|1000|384|128|numpy_hnsw_fallback_exact_query|0.0276|0.0707|0.0634|1.0000|
|synthetic 384D|5000|384|32|numpy_hnsw_fallback_exact_query|0.1252|0.4990|0.3076|1.0000|
|synthetic 384D|5000|384|64|numpy_hnsw_fallback_exact_query|0.1269|0.5201|0.3076|1.0000|
|synthetic 384D|5000|384|128|numpy_hnsw_fallback_exact_query|0.1258|0.4986|0.3076|1.0000|
|synthetic 384D|20000|384|32|numpy_hnsw_fallback_exact_query|0.6827|1.0109|1.2231|1.0000|
|synthetic 384D|20000|384|64|numpy_hnsw_fallback_exact_query|0.5865|1.0426|1.2231|1.0000|
|synthetic 384D|20000|384|128|numpy_hnsw_fallback_exact_query|0.6010|0.9930|1.2231|1.0000|
|synthetic 384D|50000|384|32|numpy_hnsw_fallback_exact_query|1.5393|2.5219|3.0542|1.0000|
|synthetic 384D|50000|384|64|numpy_hnsw_fallback_exact_query|1.5699|2.4931|3.0542|1.0000|
|synthetic 384D|50000|384|128|numpy_hnsw_fallback_exact_query|1.5352|2.6771|3.0541|1.0000|
|synthetic 512D|1000|512|32|numpy_hnsw_fallback_exact_query|0.0307|0.4735|0.0634|1.0000|
|synthetic 512D|1000|512|64|numpy_hnsw_fallback_exact_query|0.0247|0.4539|0.0634|1.0000|
|synthetic 512D|1000|512|128|numpy_hnsw_fallback_exact_query|0.0339|0.4119|0.0633|1.0000|
|synthetic 512D|5000|512|32|numpy_hnsw_fallback_exact_query|0.1448|0.5432|0.3075|1.0000|
|synthetic 512D|5000|512|64|numpy_hnsw_fallback_exact_query|0.1251|0.5602|0.3075|1.0000|
|synthetic 512D|5000|512|128|numpy_hnsw_fallback_exact_query|0.1365|0.5132|0.3075|1.0000|
|synthetic 512D|20000|512|32|numpy_hnsw_fallback_exact_query|0.5426|1.3113|1.2230|1.0000|
|synthetic 512D|20000|512|64|numpy_hnsw_fallback_exact_query|0.5650|1.4689|1.2230|1.0000|
|synthetic 512D|20000|512|128|numpy_hnsw_fallback_exact_query|0.5350|1.1694|1.2230|1.0000|
|synthetic 512D|50000|512|32|numpy_hnsw_fallback_exact_query|1.5287|2.9734|3.0541|1.0000|
|synthetic 512D|50000|512|64|numpy_hnsw_fallback_exact_query|1.5341|3.0685|3.0541|1.0000|
|synthetic 512D|50000|512|128|numpy_hnsw_fallback_exact_query|1.6746|3.7718|3.0540|1.0000|

## 可复算来源

- `results_v2/phase3_external_baselines/summary.json`
- `results_v2/phase3_ann_scaling/summary.json`
