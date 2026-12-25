# Package index

## Quickstart

Launch the app, import data, and configure Python

- [`run_app()`](https://mshin77.github.io/TextAnalysisR/reference/run_app.md)
  : Launch the TextAnalysisR app
- [`import_files()`](https://mshin77.github.io/TextAnalysisR/reference/import_files.md)
  : Process Files
- [`setup_python_env()`](https://mshin77.github.io/TextAnalysisR/reference/setup_python_env.md)
  : Setup Python Environment
- [`check_python_env()`](https://mshin77.github.io/TextAnalysisR/reference/check_python_env.md)
  : Check Python Environment Status

## Preprocessing

Text preparation and feature extraction

- [`import_news_export()`](https://mshin77.github.io/TextAnalysisR/reference/import_news_export.md)
  : Import a News-Database Export
- [`import_images()`](https://mshin77.github.io/TextAnalysisR/reference/import_images.md)
  : Import Image Files as Text
- [`remove_metadata_lines()`](https://mshin77.github.io/TextAnalysisR/reference/remove_metadata_lines.md)
  : Remove Database Metadata Lines
- [`drop_duplicate_articles()`](https://mshin77.github.io/TextAnalysisR/reference/drop_duplicate_articles.md)
  : Drop Duplicate Articles
- [`sniff_encoding()`](https://mshin77.github.io/TextAnalysisR/reference/sniff_encoding.md)
  : Detect a File's Text Encoding
- [`to_utf8()`](https://mshin77.github.io/TextAnalysisR/reference/to_utf8.md)
  : Repair Text to UTF-8
- [`unite_cols()`](https://mshin77.github.io/TextAnalysisR/reference/unite_cols.md)
  : Unite Text Columns
- [`mask_personal_info()`](https://mshin77.github.io/TextAnalysisR/reference/mask_personal_info.md)
  : Mask Names and Contact Details
- [`prep_texts()`](https://mshin77.github.io/TextAnalysisR/reference/prep_texts.md)
  : Preprocess Text Data
- [`split_texts()`](https://mshin77.github.io/TextAnalysisR/reference/split_texts.md)
  : Split Texts Into Units of Analysis
- [`detect_language()`](https://mshin77.github.io/TextAnalysisR/reference/detect_language.md)
  : Detect Corpus Language From Stopword Overlap
- [`lemmatize_tokens()`](https://mshin77.github.io/TextAnalysisR/reference/lemmatize_tokens.md)
  : Lemmatize Tokens with Batch Processing
- [`spacy_lemmatize()`](https://mshin77.github.io/TextAnalysisR/reference/spacy_lemmatize.md)
  : Lemmatize Texts with spaCy
- [`detect_multi_words()`](https://mshin77.github.io/TextAnalysisR/reference/detect_multi_words.md)
  : Detect Multi-Word Expressions
- [`get_available_dfm()`](https://mshin77.github.io/TextAnalysisR/reference/get_available_dfm.md)
  : Get Available Document-Feature Matrix with Fallback
- [`get_available_tokens()`](https://mshin77.github.io/TextAnalysisR/reference/get_available_tokens.md)
  : Get Available Tokens with Fallback

## Linguistic Analysis

POS tagging, NER, and morphology (requires Python)

- [`extract_pos_tags()`](https://mshin77.github.io/TextAnalysisR/reference/extract_pos_tags.md)
  : Extract Part-of-Speech Tags from Tokens
- [`extract_named_entities()`](https://mshin77.github.io/TextAnalysisR/reference/extract_named_entities.md)
  : Extract Named Entities from Tokens
- [`extract_morphology()`](https://mshin77.github.io/TextAnalysisR/reference/extract_morphology.md)
  : Extract Morphological Features
- [`summarize_morphology()`](https://mshin77.github.io/TextAnalysisR/reference/summarize_morphology.md)
  : Summarize Morphology Features
- [`plot_pos_frequencies()`](https://mshin77.github.io/TextAnalysisR/reference/plot_pos_frequencies.md)
  : Plot Part-of-Speech Tag Frequencies
- [`plot_entity_frequencies()`](https://mshin77.github.io/TextAnalysisR/reference/plot_entity_frequencies.md)
  : Plot Named Entity Frequencies
- [`plot_morphology_feature()`](https://mshin77.github.io/TextAnalysisR/reference/plot_morphology_feature.md)
  : Plot Morphology Feature Distribution
- [`render_displacy_ent()`](https://mshin77.github.io/TextAnalysisR/reference/render_displacy_ent.md)
  : Render displaCy Entity Visualization

## Lexical Analysis

Word frequency, keywords, readability, and dispersion

- [`calculate_word_frequency()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_word_frequency.md)
  : Analyze and Visualize Word Frequencies Across a Continuous Variable
- [`extract_keywords_keyness()`](https://mshin77.github.io/TextAnalysisR/reference/extract_keywords_keyness.md)
  : Extract Keywords Using Statistical Keyness
- [`extract_keywords_tfidf()`](https://mshin77.github.io/TextAnalysisR/reference/extract_keywords_tfidf.md)
  : Extract Keywords Using TF-IDF
- [`lexical_frequency_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/lexical_frequency_analysis.md)
  : Lexical Frequency Analysis
- [`lexical_diversity_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/lexical_diversity_analysis.md)
  : Lexical Diversity Analysis
- [`clear_lexdiv_cache()`](https://mshin77.github.io/TextAnalysisR/reference/clear_lexdiv_cache.md)
  : Clear Lexical Diversity Cache
- [`calculate_text_readability()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_text_readability.md)
  : Calculate Text Readability
- [`calculate_log_odds_ratio()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_log_odds_ratio.md)
  : Calculate Log Odds Ratio Between Categories
- [`calculate_weighted_log_odds()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_weighted_log_odds.md)
  : Calculate Weighted Log Odds Ratio
- [`calculate_lexical_dispersion()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_lexical_dispersion.md)
  : Calculate Lexical Dispersion
- [`calculate_dispersion_metrics()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_dispersion_metrics.md)
  : Calculate Dispersion Metrics
- [`plot_word_frequency()`](https://mshin77.github.io/TextAnalysisR/reference/plot_word_frequency.md)
  : Plot Word Frequency
- [`plot_tfidf_keywords()`](https://mshin77.github.io/TextAnalysisR/reference/plot_tfidf_keywords.md)
  : Plot TF-IDF Keywords
- [`plot_keyness_keywords()`](https://mshin77.github.io/TextAnalysisR/reference/plot_keyness_keywords.md)
  : Plot Statistical Keyness
- [`plot_keyword_comparison()`](https://mshin77.github.io/TextAnalysisR/reference/plot_keyword_comparison.md)
  : Plot Keyword Comparison (TF-IDF vs Frequency)
- [`plot_ngram_frequency()`](https://mshin77.github.io/TextAnalysisR/reference/plot_ngram_frequency.md)
  : Plot N-gram Frequency
- [`plot_mwe_frequency()`](https://mshin77.github.io/TextAnalysisR/reference/plot_mwe_frequency.md)
  : Plot Multi-Word Expression Frequency
- [`plot_readability_distribution()`](https://mshin77.github.io/TextAnalysisR/reference/plot_readability_distribution.md)
  : Plot Readability Distribution
- [`plot_readability_by_group()`](https://mshin77.github.io/TextAnalysisR/reference/plot_readability_by_group.md)
  : Plot Readability by Group
- [`plot_top_readability_documents()`](https://mshin77.github.io/TextAnalysisR/reference/plot_top_readability_documents.md)
  : Plot Top Documents by Readability
- [`plot_lexical_diversity_distribution()`](https://mshin77.github.io/TextAnalysisR/reference/plot_lexical_diversity_distribution.md)
  : Plot Lexical Diversity Distribution
- [`plot_log_odds_ratio()`](https://mshin77.github.io/TextAnalysisR/reference/plot_log_odds_ratio.md)
  : Plot Log Odds Ratio
- [`plot_weighted_log_odds()`](https://mshin77.github.io/TextAnalysisR/reference/plot_weighted_log_odds.md)
  : Plot Weighted Log Odds
- [`plot_lexical_dispersion()`](https://mshin77.github.io/TextAnalysisR/reference/plot_lexical_dispersion.md)
  : Plot Lexical Dispersion

## Sentiment Analysis

Lexicon and embedding-based sentiment

- [`analyze_sentiment()`](https://mshin77.github.io/TextAnalysisR/reference/analyze_sentiment.md)
  : Analyze Text Sentiment
- [`sentiment_lexicon_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_lexicon_analysis.md)
  : Analyze Sentiment Using Tidytext Lexicons
- [`sentiment_valence_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_valence_analysis.md)
  : Valence-Shifter Sentiment Analysis
- [`domain_neutral_terms()`](https://mshin77.github.io/TextAnalysisR/reference/domain_neutral_terms.md)
  : Topic Words Treated as Neutral in Sentiment Scoring
- [`sentiment_embedding_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_embedding_analysis.md)
  : Embedding-Based Sentiment Analysis
- [`plot_sentiment_boxplot()`](https://mshin77.github.io/TextAnalysisR/reference/plot_sentiment_boxplot.md)
  : Plot Sentiment Box Plot by Category
- [`plot_sentiment_by_category()`](https://mshin77.github.io/TextAnalysisR/reference/plot_sentiment_by_category.md)
  : Plot Sentiment by Category
- [`plot_sentiment_contribution()`](https://mshin77.github.io/TextAnalysisR/reference/plot_sentiment_contribution.md)
  : Plot Word Contributions to Sentiment
- [`plot_sentiment_distribution()`](https://mshin77.github.io/TextAnalysisR/reference/plot_sentiment_distribution.md)
  : Plot Sentiment Distribution
- [`plot_sentiment_violin()`](https://mshin77.github.io/TextAnalysisR/reference/plot_sentiment_violin.md)
  : Plot Sentiment Violin Plot by Category
- [`plot_emotion_radar()`](https://mshin77.github.io/TextAnalysisR/reference/plot_emotion_radar.md)
  : Plot Emotion Radar Chart
- [`plot_document_sentiment_trajectory()`](https://mshin77.github.io/TextAnalysisR/reference/plot_document_sentiment_trajectory.md)
  : Plot Document Sentiment Trajectory
- [`get_sentiment_color()`](https://mshin77.github.io/TextAnalysisR/reference/get_sentiment_color.md)
  : Generate Sentiment Color Gradient
- [`get_sentiment_colors()`](https://mshin77.github.io/TextAnalysisR/reference/get_sentiment_colors.md)
  : Get Sentiment Color Palette

## Semantic Analysis

Similarity, clustering, and networks

- [`generate_embeddings()`](https://mshin77.github.io/TextAnalysisR/reference/generate_embeddings.md)
  : Generate Embeddings
- [`reduce_dimensions()`](https://mshin77.github.io/TextAnalysisR/reference/reduce_dimensions.md)
  : Dimensionality Reduction Analysis
- [`calculate_document_similarity()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_document_similarity.md)
  : Calculate Document Similarity
- [`calculate_similarity_robust()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_similarity_robust.md)
  : Calculate Document Similarity with Fallbacks
- [`calculate_cosine_similarity()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_cosine_similarity.md)
  : Calculate Cosine Similarity Matrix
- [`semantic_similarity_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/semantic_similarity_analysis.md)
  : Semantic Similarity Analysis
- [`semantic_document_clustering()`](https://mshin77.github.io/TextAnalysisR/reference/semantic_document_clustering.md)
  : Semantic Document Clustering
- [`cluster_embeddings()`](https://mshin77.github.io/TextAnalysisR/reference/cluster_embeddings.md)
  : Embedding-Based Document Clustering
- [`analyze_document_clustering()`](https://mshin77.github.io/TextAnalysisR/reference/analyze_document_clustering.md)
  : Analyze Document Clustering
- [`export_document_clustering()`](https://mshin77.github.io/TextAnalysisR/reference/export_document_clustering.md)
  : Export Document Clustering Analysis
- [`generate_cluster_labels()`](https://mshin77.github.io/TextAnalysisR/reference/generate_cluster_labels.md)
  : Generate Cluster Label Suggestions (Human-in-the-Loop)
- [`generate_cluster_labels_auto()`](https://mshin77.github.io/TextAnalysisR/reference/generate_cluster_labels_auto.md)
  : Generate Cluster Labels
- [`analyze_semantic_evolution()`](https://mshin77.github.io/TextAnalysisR/reference/analyze_semantic_evolution.md)
  : Analyze Semantic Evolution
- [`word_co_occurrence_network()`](https://mshin77.github.io/TextAnalysisR/reference/word_co_occurrence_network.md)
  : Analyze and Visualize Word Co-occurrence Networks
- [`word_correlation_network()`](https://mshin77.github.io/TextAnalysisR/reference/word_correlation_network.md)
  : Analyze and Visualize Word Correlation Networks
- [`plot_semantic_viz()`](https://mshin77.github.io/TextAnalysisR/reference/plot_semantic_viz.md)
  : Plot Semantic Analysis Visualization
- [`plot_similarity_heatmap()`](https://mshin77.github.io/TextAnalysisR/reference/plot_similarity_heatmap.md)
  : Plot Document Similarity Heatmap
- [`plot_cross_category_heatmap()`](https://mshin77.github.io/TextAnalysisR/reference/plot_cross_category_heatmap.md)
  : Plot Cross-Category Similarity Comparison
- [`plot_cluster_terms()`](https://mshin77.github.io/TextAnalysisR/reference/plot_cluster_terms.md)
  : Plot Cluster Top Terms

## Topic Modeling

STM and embedding-based models, validation, and quality metrics

- [`find_optimal_k()`](https://mshin77.github.io/TextAnalysisR/reference/find_optimal_k.md)
  : Find Optimal Number of Topics
- [`fit_embedding_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_embedding_model.md)
  : Fit Embedding-Based Topic Model
- [`fit_semantic_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_semantic_model.md)
  : Fit Semantic Model
- [`fit_temporal_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_temporal_model.md)
  : Fit Temporal Topic Model
- [`cluster_embedding_topics()`](https://mshin77.github.io/TextAnalysisR/reference/cluster_embedding_topics.md)
  : Embedding-Based Topic Discovery
- [`auto_tune_embedding_topics()`](https://mshin77.github.io/TextAnalysisR/reference/auto_tune_embedding_topics.md)
  : Auto-tune BERTopic Hyperparameters
- [`assess_embedding_stability()`](https://mshin77.github.io/TextAnalysisR/reference/assess_embedding_stability.md)
  : Assess Embedding Topic Model Stability
- [`search_embedding_topics()`](https://mshin77.github.io/TextAnalysisR/reference/search_embedding_topics.md)
  : Search Clustering Settings for Embedding Topics
- [`plot_embedding_search()`](https://mshin77.github.io/TextAnalysisR/reference/plot_embedding_search.md)
  : Plot Embedding Topic Search
- [`save_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/save_topic_model.md)
  : Save a Fitted Topic Model
- [`load_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/load_topic_model.md)
  : Load a Fitted Topic Model
- [`transform_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/transform_topic_model.md)
  : Assign New Documents to a Fitted Topic Model
- [`get_topic_terms()`](https://mshin77.github.io/TextAnalysisR/reference/get_topic_terms.md)
  : Select Top Terms for Each Topic
- [`get_topic_prevalence()`](https://mshin77.github.io/TextAnalysisR/reference/get_topic_prevalence.md)
  : Get Topic Prevalence (Gamma) from STM Model
- [`get_topic_texts()`](https://mshin77.github.io/TextAnalysisR/reference/get_topic_texts.md)
  : Convert Topic Terms to Text Strings
- [`extract_topic_terms_df()`](https://mshin77.github.io/TextAnalysisR/reference/extract_topic_terms_df.md)
  : Build a topic-term data frame from any supported topic model
- [`calculate_topic_probability()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_topic_probability.md)
  : Calculate Topic Probabilities
- [`calculate_topic_stability()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_topic_stability.md)
  : Calculate Topic Stability
- [`identify_topic_trends()`](https://mshin77.github.io/TextAnalysisR/reference/identify_topic_trends.md)
  : Identify Topic Trends
- [`calculate_topic_words_by_period()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_topic_words_by_period.md)
  : Calculate Topic Words by Period
- [`link_period_topics()`](https://mshin77.github.io/TextAnalysisR/reference/link_period_topics.md)
  : Link Topics Across Periods
- [`plot_topic_evolution()`](https://mshin77.github.io/TextAnalysisR/reference/plot_topic_evolution.md)
  : Plot Topic Evolution
- [`plot_topic_trend_curves()`](https://mshin77.github.io/TextAnalysisR/reference/plot_topic_trend_curves.md)
  : Plot Topic Trend Curves
- [`generate_topic_labels()`](https://mshin77.github.io/TextAnalysisR/reference/generate_topic_labels.md)
  : Generate Topic Labels Using AI
- [`generate_topic_content()`](https://mshin77.github.io/TextAnalysisR/reference/generate_topic_content.md)
  : Generate Content from Topic Terms
- [`plot_topic_probability()`](https://mshin77.github.io/TextAnalysisR/reference/plot_topic_probability.md)
  : Plot Per-Document Per-Topic Probabilities
- [`estimate_topic_effects()`](https://mshin77.github.io/TextAnalysisR/reference/estimate_topic_effects.md)
  : Estimate topic prevalence effects from an STM model
- [`plot_topic_effects_categorical()`](https://mshin77.github.io/TextAnalysisR/reference/plot_topic_effects_categorical.md)
  : Plot Topic Effects for Categorical Variables
- [`plot_topic_effects_continuous()`](https://mshin77.github.io/TextAnalysisR/reference/plot_topic_effects_continuous.md)
  : Plot Topic Effects for Continuous Variables
- [`plot_word_probability()`](https://mshin77.github.io/TextAnalysisR/reference/plot_word_probability.md)
  : Plot Word Probabilities by Topic
- [`plot_model_comparison()`](https://mshin77.github.io/TextAnalysisR/reference/plot_model_comparison.md)
  : Plot Topic Model Comparison Scatter
- [`plot_quality_metrics()`](https://mshin77.github.io/TextAnalysisR/reference/plot_quality_metrics.md)
  : Plot Topic Model Quality Metrics
- [`plot_term_trends_continuous()`](https://mshin77.github.io/TextAnalysisR/reference/plot_term_trends_continuous.md)
  : Plot Term Frequency Trends by Continuous Variable
- [`validate_cross_models()`](https://mshin77.github.io/TextAnalysisR/reference/validate_cross_models.md)
  : Cross-Analysis Validation
- [`validate_semantic_coherence()`](https://mshin77.github.io/TextAnalysisR/reference/validate_semantic_coherence.md)
  : Validate Semantic Coherence
- [`calculate_coherence()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_coherence.md)
  : Topic Coherence in Embedding Space
- [`generate_semantic_topic_keywords()`](https://mshin77.github.io/TextAnalysisR/reference/generate_semantic_topic_keywords.md)
  : Generate Semantic Topic Keywords (c-TF-IDF)
- [`calculate_clustering_metrics()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_clustering_metrics.md)
  : Calculate Clustering Quality Metrics
- [`calculate_cross_similarity()`](https://mshin77.github.io/TextAnalysisR/reference/calculate_cross_similarity.md)
  : Calculate Cross-Matrix Cosine Similarity
- [`analyze_similarity_gaps()`](https://mshin77.github.io/TextAnalysisR/reference/analyze_similarity_gaps.md)
  : Analyze Similarity Gaps Between Categories
- [`extract_cross_category_similarities()`](https://mshin77.github.io/TextAnalysisR/reference/extract_cross_category_similarities.md)
  : Extract Cross-Category Similarities from Full Similarity Matrix

## Qualitative Coding

Codebook application, agreement, refinement trail, and category
confirmation

- [`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md)
  : Apply a Codebook to Texts
- [`code_retest()`](https://mshin77.github.io/TextAnalysisR/reference/code_retest.md)
  : AI Coding Retest Stability
- [`code_provenance()`](https://mshin77.github.io/TextAnalysisR/reference/code_provenance.md)
  : Coding Run Provenance
- [`code_agreement()`](https://mshin77.github.io/TextAnalysisR/reference/code_agreement.md)
  : Inter-Coder Agreement From Code Assignments
- [`uncoded_units()`](https://mshin77.github.io/TextAnalysisR/reference/uncoded_units.md)
  : Units With No Code Assigned
- [`merge_codes()`](https://mshin77.github.io/TextAnalysisR/reference/merge_codes.md)
  : Combine Coder Assignment Files
- [`add_memo()`](https://mshin77.github.io/TextAnalysisR/reference/add_memo.md)
  : Attach an Analytic Memo to a Unit or Category
- [`get_memos()`](https://mshin77.github.io/TextAnalysisR/reference/get_memos.md)
  : Retrieve Analytic Memos
- [`log_round()`](https://mshin77.github.io/TextAnalysisR/reference/log_round.md)
  : Record a Refinement Round
- [`round_summary()`](https://mshin77.github.io/TextAnalysisR/reference/round_summary.md)
  : Coverage Trend Across Refinement Rounds
- [`code_saturation()`](https://mshin77.github.io/TextAnalysisR/reference/code_saturation.md)
  : Code Saturation Curve
- [`code_cooccurrence()`](https://mshin77.github.io/TextAnalysisR/reference/code_cooccurrence.md)
  : Code Co-occurrence
- [`code_themes()`](https://mshin77.github.io/TextAnalysisR/reference/code_themes.md)
  : Themes From Coded Units
- [`export_project()`](https://mshin77.github.io/TextAnalysisR/reference/export_project.md)
  : Export a Coding Project for Other Coding Software
- [`group_evidence()`](https://mshin77.github.io/TextAnalysisR/reference/group_evidence.md)
  : Evidence for Ruling on Each Group
- [`suggest_group_labels()`](https://mshin77.github.io/TextAnalysisR/reference/suggest_group_labels.md)
  : Suggest a Label and Definition for Each Group
- [`topic_label_table()`](https://mshin77.github.io/TextAnalysisR/reference/topic_label_table.md)
  : Topic Label Table for Coders
- [`write_label_workbook()`](https://mshin77.github.io/TextAnalysisR/reference/write_label_workbook.md)
  : Write the Topic Label Table to Excel
- [`score_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/score_topic_words.md)
  : Score the Words of Each Topic
- [`top_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/top_topic_words.md)
  : Top Words of Each Topic
- [`plot_topic_hierarchy()`](https://mshin77.github.io/TextAnalysisR/reference/plot_topic_hierarchy.md)
  : Plot the Topic Hierarchy
- [`write_sentence_workbook()`](https://mshin77.github.io/TextAnalysisR/reference/write_sentence_workbook.md)
  : Write Topics and Their Sentences to Excel
- [`check_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/check_ruling.md)
  : Check One Round of Verdicts
- [`apply_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/apply_ruling.md)
  : Apply Keep, Split, Merge, and Drop Verdicts to a Grouping
- [`replay_rulings()`](https://mshin77.github.io/TextAnalysisR/reference/replay_rulings.md)
  : Replay Every Recorded Round
- [`ruling_settled()`](https://mshin77.github.io/TextAnalysisR/reference/ruling_settled.md)
  : Has the Refinement Settled?
- [`log_units_read()`](https://mshin77.github.io/TextAnalysisR/reference/log_units_read.md)
  : Record Units Read During Refinement
- [`draw_holdout()`](https://mshin77.github.io/TextAnalysisR/reference/draw_holdout.md)
  : Draw a Blind Holdout From Units Never Read
- [`new_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/new_coding_project.md)
  : Start a Qualitative Coding Project
- [`save_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/save_coding_project.md)
  : Save a Qualitative Coding Project
- [`read_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/read_coding_project.md)
  : Read a Qualitative Coding Project
- [`validate_categories()`](https://mshin77.github.io/TextAnalysisR/reference/validate_categories.md)
  : Confirm Categories With Supervised Learning
- [`tfidf_features()`](https://mshin77.github.io/TextAnalysisR/reference/tfidf_features.md)
  : Word Features for Pattern Confirmation
- [`assign_noise()`](https://mshin77.github.io/TextAnalysisR/reference/assign_noise.md)
  : Assign Unclustered Documents to Confirmed Categories
- [`align_categories()`](https://mshin77.github.io/TextAnalysisR/reference/align_categories.md)
  : Compare Human Codes With Machine Categories

## AI & Multimodal

LLM integration, embeddings, PDF extraction, and vision AI

- [`call_llm_api()`](https://mshin77.github.io/TextAnalysisR/reference/call_llm_api.md)
  : Call LLM API
- [`check_vision_models()`](https://mshin77.github.io/TextAnalysisR/reference/check_vision_models.md)
  : Check Vision Model Availability
- [`describe_image()`](https://mshin77.github.io/TextAnalysisR/reference/describe_image.md)
  : Describe Image Using Vision LLM
- [`get_best_embeddings()`](https://mshin77.github.io/TextAnalysisR/reference/get_best_embeddings.md)
  : Get Best Available Embeddings
- [`run_rag_search()`](https://mshin77.github.io/TextAnalysisR/reference/run_rag_search.md)
  : RAG Semantic Search
- [`analyze_sentiment_llm()`](https://mshin77.github.io/TextAnalysisR/reference/analyze_sentiment_llm.md)
  : LLM-based Sentiment Analysis
- [`get_content_type_prompt()`](https://mshin77.github.io/TextAnalysisR/reference/get_content_type_prompt.md)
  : Get Default System Prompt for Content Type
- [`get_content_type_user_template()`](https://mshin77.github.io/TextAnalysisR/reference/get_content_type_user_template.md)
  : Get Default User Prompt Template for Content Type
- [`process_pdf_unified()`](https://mshin77.github.io/TextAnalysisR/reference/process_pdf_unified.md)
  : Process PDF File (Unified Entry Point)
- [`extract_tables_from_pdf_py()`](https://mshin77.github.io/TextAnalysisR/reference/extract_tables_from_pdf_py.md)
  : Extract Tables from PDF using Python
- [`detect_language_llm()`](https://mshin77.github.io/TextAnalysisR/reference/detect_language_llm.md)
  : Detect Corpus Language With an LLM
- [`detect_pdf_content_type()`](https://mshin77.github.io/TextAnalysisR/reference/detect_pdf_content_type.md)
  : Detect PDF Content Type

## Data

Example datasets

- [`SpecialEduTech`](https://mshin77.github.io/TextAnalysisR/reference/SpecialEduTech.md)
  : Special education technology bibliographic data
- [`acronym`](https://mshin77.github.io/TextAnalysisR/reference/acronym.md)
  : Acronym List
- [`stm_15`](https://mshin77.github.io/TextAnalysisR/reference/stm_15.md)
  : An example structure of a structural topic model
- [`stopwords_list`](https://mshin77.github.io/TextAnalysisR/reference/stopwords_list.md)
  : Stopwords List
