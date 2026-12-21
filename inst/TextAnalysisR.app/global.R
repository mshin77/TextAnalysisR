is_web <- TextAnalysisR:::check_web_deployment()
textdata_cache <- if (requireNamespace("rappdirs", quietly = TRUE)) rappdirs::user_cache_dir("textdata") else tempdir()
sentiment_lexicons <- c("Valence shifters (sentimentr)" = "sentimentr", "AFINN" = "afinn", "Bing" = "bing", "NRC" = "nrc")
lexicon_files <- file.path(textdata_cache, c("sentimentr", "afinn/afinn_111.rds", "bing", "nrc/NRCWordEmotion.rds"))
sentiment_lexicons <- sentiment_lexicons[sentiment_lexicons %in% c("sentimentr", "bing") | file.exists(lexicon_files)]
is_remote <- is_web || nzchar(Sys.getenv("TEXTANALYSISR_HOSTED"))

block_remote_rds <- function(name) {
  if (is_remote && any(tolower(tools::file_ext(name)) == "rds")) {
    stop(".rds files are not accepted on the hosted app. Use CSV or XLSX, or run the app locally.", call. = FALSE)
  }
  invisible(TRUE)
}

# python module probe
.py_modules <- new.env(parent = emptyenv())

py_has_module <- function(name) {
  if (!grepl("^[A-Za-z0-9_.]+$", name)) return(NA)
  hit <- .py_modules[[name]]
  if (!is.null(hit)) return(hit)
  ok <- tryCatch(
    reticulate::py_run_string(sprintf(
      "import importlib.util as _u; _ok = _u.find_spec('%s') is not None", name))$`_ok`,
    error = function(e) NA
  )
  if (!is.na(ok)) .py_modules[[name]] <- ok
  ok
}

# tab ui cache
.ui_cache <- new.env(parent = emptyenv())

cached_ui <- function(name, build) {
  if (is.null(.ui_cache[[name]])) .ui_cache[[name]] <- build()
  .ui_cache[[name]]
}

# ai budget
.ai_usage <- new.env(parent = emptyenv())
.ai_usage$calls <- list()
.ai_usage$day <- as.Date(NA)
.ai_usage$day_calls <- 0L

.ai_caps <- list(
  minute = as.integer(Sys.getenv("TEXTANALYSISR_AI_PER_MINUTE", "10")),
  hour = as.integer(Sys.getenv("TEXTANALYSISR_AI_PER_HOUR", "60")),
  day = as.integer(Sys.getenv("TEXTANALYSISR_AI_PER_DAY", "500")),
  site_day = as.integer(Sys.getenv("TEXTANALYSISR_AI_SITE_DAY", "3000"))
)

client_id <- function(session) {
  fwd <- session$request$HTTP_X_FORWARDED_FOR
  ip <- if (!is.null(fwd) && nzchar(fwd)) trimws(strsplit(fwd, ",")[[1]][1])
        else session$request$REMOTE_ADDR
  if (is.null(ip) || !nzchar(ip)) "unknown" else ip
}

.user_requests <- local({
  store <- list()
  function(value) if (missing(value)) store else store <<- value
})

guard_ai_usage <- function(session) {
  if (!is_remote) return(invisible(TRUE))

  now <- Sys.time()
  today <- Sys.Date()
  if (!identical(.ai_usage$day, today)) {
    .ai_usage$day <- today
    .ai_usage$day_calls <- 0L
    .ai_usage$calls <- list()
  }

  if (.ai_usage$day_calls >= .ai_caps$site_day) {
    stop("The shared daily AI budget for this site is used up. ",
         "Enter a personal API key in the sidebar, or try again tomorrow.", call. = FALSE)
  }

  id <- client_id(session)
  seen <- .ai_usage$calls[[id]]
  age <- if (length(seen) > 0) as.numeric(difftime(now, seen, units = "secs")) else numeric(0)
  seen <- seen[age < 86400]
  age <- age[age < 86400]

  over <- c(minute = sum(age < 60) >= .ai_caps$minute,
            hour = sum(age < 3600) >= .ai_caps$hour,
            day = length(seen) >= .ai_caps$day)

  if (any(over)) {
    .ai_usage$calls[[id]] <- seen
    stop(sprintf("AI request limit reached (per %s). Wait and try again, or enter a personal API key in the sidebar.",
                 paste(names(over)[over], collapse = ", ")), call. = FALSE)
  }

  .ai_usage$calls[[id]] <- c(seen, now)
  .ai_usage$day_calls <- .ai_usage$day_calls + 1L
  invisible(TRUE)
}


# process-wide (not per-session) so a closing session cannot reset the limit for a concurrent one
options(shiny.maxRequestSize = 100 * 1024^2, shiny.timeout = 300)
# wide tables scroll inside their column on narrow screens
options(DT.options = list(scrollX = TRUE))

server_gemini_key <- trimws(Sys.getenv("GEMINI_API_KEY", ""))
has_server_gemini <- nzchar(server_gemini_key)
server_gemini_model <- trimws(Sys.getenv("GEMINI_DEFAULT_MODEL", "gemini-3.8-flash"))

.gemini_provider_label <- if (has_server_gemini) "Gemini" else "Gemini (API key required)"
.llm_provider_choices <- c("OpenAI (API key required)" = "openai", "gemini")
names(.llm_provider_choices)[2] <- .gemini_provider_label
.llm_provider_default <- "gemini"
# a local Ollama server is reachable only when the app runs on the same machine
.llm_provider_choices_local <- if (is_remote) .llm_provider_choices else c(.llm_provider_choices, "Ollama (local, no key, llama3.2)" = "ollama")

# one entity palette for badges, swatches, highlights and plots; white text reaches 4.5:1 on each
.entity_colors <- c(
  "PERSON" = "#c2185b", "ORG" = "#1565c0", "GPE" = "#2e7d32",
  "DATE" = "#b35300", "MONEY" = "#9C3AD7", "CARDINAL" = "#546e7a",
  "ORDINAL" = "#866358", "PERCENT" = "#00838f", "PRODUCT" = "#5060D5",
  "EVENT" = "#c62828", "WORK_OF_ART" = "#734FE2", "LAW" = "#03786A",
  "LANGUAGE" = "#33691e", "LOC" = "#0277bd", "FAC" = "#827717",
  "NORP" = "#b45309", "TIME" = "#bf360c", "QUANTITY" = "#5f7381",
  "DISABILITY" = "#c2185b", "MATHEMATICS" = "#357a38", "TECHNOLOGY" = "#c2410c",
  "THEME" = "#7c4dff", "CODE" = "#37474f", "CATEGORY" = "#00796b", "CUSTOM" = "#d81b60"
)
.entity_colors_js <- paste(sprintf("'%s': '%s'", names(.entity_colors), .entity_colors), collapse = ", ")

dt_table <- function(...) {
  dt <- DT::datatable(..., callback = DT::JS("table.on('keydown', 'tbody input', function(e) { if (e.key === 'Enter') this.blur(); });"))
  d <- dt$x$data
  if (!is.data.frame(d)) return(dt)
  is_decimal <- vapply(d, function(x) is.numeric(x) && any(abs(x - round(x)) > 1e-9, na.rm = TRUE), logical(1))
  is_tiny <- vapply(d, function(x) is.numeric(x) && any(x != 0 & abs(x) < 5e-4, na.rm = TRUE), logical(1))
  round_cols <- names(d)[is_decimal & !is_tiny]
  sig_cols <- names(d)[is_decimal & is_tiny]
  if (length(round_cols)) dt <- DT::formatRound(dt, round_cols, digits = 3)
  if (length(sig_cols)) dt <- DT::formatSignif(dt, sig_cols, digits = 3)
  dt
}

plot_note <- function(message) TextAnalysisR::plot_error(message, color = "#475569")

# cached model staleness check must not hang the session
# restored on app stop, also when started with shiny::runApp() instead of run_app()
.hf_env_before <- Sys.getenv(c("HF_HUB_ETAG_TIMEOUT", "HF_HUB_DISABLE_TELEMETRY"), unset = NA)
shiny::onStop(function() {
  Sys.unsetenv(names(.hf_env_before)[is.na(.hf_env_before)])
  if (any(!is.na(.hf_env_before))) do.call(Sys.setenv, as.list(.hf_env_before[!is.na(.hf_env_before)]))
})
Sys.setenv(HF_HUB_ETAG_TIMEOUT = Sys.getenv("HF_HUB_ETAG_TIMEOUT", "5"))
Sys.setenv(HF_HUB_DISABLE_TELEMETRY = Sys.getenv("HF_HUB_DISABLE_TELEMETRY", "1"))

.stopword_languages <- c(
  "Danish" = "da", "Dutch" = "nl", "English" = "en", "Finnish" = "fi",
  "French" = "fr", "German" = "de", "Hungarian" = "hu", "Irish" = "ir",
  "Italian" = "it", "Norwegian" = "no", "Portuguese" = "pt", "Romanian" = "ro",
  "Russian" = "ru", "Spanish" = "es", "Swedish" = "sv"
)

.spacy_models <- c(
  "English" = "en_core_web_sm", "Chinese" = "zh_core_web_sm",
  "Dutch" = "nl_core_news_sm", "French" = "fr_core_news_sm",
  "German" = "de_core_news_sm", "Italian" = "it_core_news_sm",
  "Japanese" = "ja_core_news_sm", "Korean" = "ko_core_news_sm",
  "Portuguese" = "pt_core_news_sm", "Russian" = "ru_core_news_sm",
  "Spanish" = "es_core_news_sm", "Multilingual (NER only)" = "xx_ent_wiki_sm"
)

.spacy_models_shipped <- Sys.getenv("TEXTANALYSISR_SPACY_MODELS", "")
if (is_remote) {
  .spacy_models <- if (nzchar(.spacy_models_shipped)) {
    keep <- trimws(strsplit(.spacy_models_shipped, ",")[[1]])
    .spacy_models[.spacy_models %in% keep]
  } else {
    .spacy_models[.spacy_models == "en_core_web_sm"]
  }
}

.embed_provider_choices <- c("Sentence Transformers (local, no key)" = "sentence-transformers", "OpenAI (API key required)" = "openai", "gemini")
names(.embed_provider_choices)[3] <- .gemini_provider_label
.embed_provider_default <- if (has_server_gemini) "gemini" else "sentence-transformers"

shiny::enableBookmarking("disable")

# ragg is Shiny's default plot device; a broken system libtiff makes every renderPlot fail
options(shiny.useragg = isTRUE(tryCatch({
  f <- tempfile(fileext = ".png")
  ragg::agg_png(f)
  grDevices::dev.off()
  unlink(f)
  TRUE
}, error = function(e) FALSE)))

.spline_or_linear <- function(var, unique_values) {
  df <- min(4, unique_values - 1)
  if (df >= 3) paste0("s(", var, ", df = ", df, ")") else var
}

.cluster_display_names <- function(ids, ai_labels = NULL, mapping = NULL) {
  vapply(as.character(ids), function(id) {
    if (id == "0") return("Outlier")
    lbl <- if (!is.null(ai_labels)) ai_labels[[id]] else NULL
    if (!is.null(lbl) && nzchar(lbl)) return(lbl)
    paste("Cluster", if (is.null(mapping)) id else mapping[[id]])
  }, character(1), USE.NAMES = FALSE)
}

.ai_mark <- function() {
  shiny::tags$i("✦", class = "icon-ai", `aria-hidden` = "true",
                style = "font-style: normal; margin-right: 6px;")
}

.hl <- function(x) tags$strong(x, style = "color: #4269BF;", .noWS = "outside")

.tab_placeholder <- function(icon_name, ..., width = 400) {
  icon_tag <- if (is.null(icon_name)) {
    NULL
  } else if (inherits(icon_name, "shiny.tag")) {
    icon_name
  } else {
    tags$i(class = paste0("fa fa-", icon_name), `aria-hidden` = "true",
           style = "font-size: 48px; color: #CBD5E1; margin-bottom: 20px; display: block;")
  }
  parts <- list(...)
  last <- parts[[length(parts)]]
  ends_open <- is.character(last) && !grepl("[.!?:]\\s*$", last)
  if (ends_open) parts[[length(parts)]] <- paste0(sub("\\s+$", "", last), ".")
  body <- tags$p(parts,
                 style = "font-size: 18px; font-weight: 400; line-height: 1.7; color: #475569; margin: 0;")
  inner <- if (is.null(width)) {
    tagList(icon_tag, body)
  } else {
    div(style = paste0("max-width: ", width, "px; margin: 0 auto;"), icon_tag, body)
  }
  div(style = "padding: 60px 40px; text-align: center;", inner)
}

.cluster_placeholder <- function(icon_name, heading, hint) {
  .tab_placeholder(icon_name, paste0(heading, ". "), hint)
}

.password_input <- function(inputId, label, value = "", placeholder = NULL) {
  if (isTRUE(has_server_gemini) && grepl("gemini", inputId, ignore.case = TRUE)) {
    placeholder <- "AIza..."
  }
  pw <- shiny::passwordInput(inputId, label, value = value, placeholder = placeholder)
  pw$children <- lapply(pw$children, function(ch) {
    if (inherits(ch, "shiny.tag") && identical(ch$name, "input")) {
      ch$attribs$autocomplete <- "new-password"
    }
    ch
  })
  pw
}

topic_modeling_ui_content <- function() {
      sidebarLayout(
        sidebarPanel(
          width = 3,
          class = "sidebar-panel",

          tags$h5(HTML("<strong>Topic modeling approach</strong>"), style = "color: #4269BF; margin-bottom: 10px;"),
          tags$div(
            id = "topic_modeling_path",
            class = "shiny-input-radiogroup shiny-input-container",
            role = "radiogroup",
            tags$div(
              class = "radio",
              style = "display: flex; align-items: center; margin-bottom: 8px;",
              tags$label(
                style = "margin-bottom: 0; display: flex; align-items: center; width: 100%;",
                tags$input(
                  type = "radio",
                  name = "topic_modeling_path",
                  value = "probability",
                  checked = "checked"
                ),
                tags$span("Structural Topic Model", style = "margin-left: 5px;"),
                conditionalPanel(condition = "input.conditioned3 == 4",
                  actionLink("showSTMInfo", icon("info-circle"),
                            style = "color: #4269BF; font-size: 16px; margin-left: 8px;",
                            title = "STM guide",
                            `aria-label` = "STM guide"))
              )
            ),
            tags$div(
              class = "radio",
              style = "display: flex; align-items: center; margin-bottom: 8px;",
              tags$label(
                style = "margin-bottom: 0; display: flex; align-items: center; width: 100%;",
                tags$input(
                  type = "radio",
                  name = "topic_modeling_path",
                  value = "embedding"
                ),
                tags$span("Embedding-Based Topic Model", style = "margin-left: 5px;"),
                conditionalPanel(condition = "input.conditioned3 == 4",
                  actionLink("showEmbeddingTopicsInfo", icon("info-circle"),
                            style = "color: #4269BF; font-size: 16px; margin-left: 8px;",
                            title = "Embedding topic model guide",
                            `aria-label` = "Learn about Embedding-Based Topics"))
              )
            )
          ),
          hr(),

          conditionalPanel(
            condition = "input.topic_modeling_path == 'probability' && input.conditioned3 == 4 && input.searchKSubtabs != 'ai_rec'",
            tags$h5(
              HTML("<strong>Evaluate optimal topic number (K)</strong> <a href='https://github.com/bstewart/stm' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"),
              style = "color: #4269BF; margin-bottom: 10px;"
            ),
            sliderInput(
              "stm_K_range",
              "Range of topic numbers",
              value = c(5, 10),
              min = 2,
              max = 50
            ),
            selectizeInput(
              "stm_categorical_var",
              "Categorical covariate(s)",
              choices = NULL,
              multiple = TRUE,
              options = list(placeholder = "Optional")
            ),
            selectizeInput(
              "stm_continuous_var",
              "Continuous covariate(s)",
              choices = NULL,
              multiple = TRUE,
              options = list(placeholder = "Optional")
            ),
            tags$details(
              class = "qc-options",
              tags$summary("Model options"),
              selectInput("stm_init_type_search", "Initialization type",
                choices = c("Spectral", "LDA", "Random", "Custom"),
                selected = "Spectral"
              ),
              radioButtons("stm_gamma_prior_search", "Gamma prior",
                choices = c("Pooled", "L1"),
                selected = "Pooled"
              ),
              radioButtons("stm_kappa_prior_search", "Kappa prior",
                choices = c("L1", "Jeffreys"),
                selected = "L1"
              ),
              numericInput("stm_max_em_its_search", "Max EM iterations",
                value = 500, min = 100, max = 2000, step = 50
              )
            ),
            div(
              style = "margin-bottom: 15px;",
              actionButton("stm_search", "Search K", class = "btn-primary btn-block")
            )
          ),
          conditionalPanel(
            condition = "input.topic_modeling_path == 'probability' && input.conditioned3 == 5",
            tags$h5(strong("Structural topic model"), style = "color: #4269BF; margin-bottom: 10px;"),
            uiOutput("stm_k_selector_uiOutput"),
            selectInput(
              "stm_topic_measure",
              "Topic term measure",
              choices = c(
                "FREX" = "frex",
                "Lift" = "lift",
                "Score" = "score",
                "Probability" = "beta"
              ),
              selected = "frex"
            ),
            conditionalPanel(
              condition = "input.stm_topic_measure == 'frex'",
              sliderInput(
                "stm_top_term_number_frex",
                "Top terms (FREX)",
                value = 5,
                min = 0,
                max = 50
              )
            ),
            conditionalPanel(
              condition = "input.stm_topic_measure == 'lift'",
              sliderInput(
                "stm_top_term_number_lift",
                "Top terms (Lift)",
                value = 5,
                min = 0,
                max = 50
              )
            ),
            conditionalPanel(
              condition = "input.stm_topic_measure == 'score'",
              sliderInput(
                "stm_top_term_number_score",
                "Top terms (Score)",
                value = 5,
                min = 0,
                max = 50
              )
            ),
            conditionalPanel(
              condition = "input.stm_topic_measure == 'beta'",
              sliderInput(
                "stm_top_term_number_beta",
                "Top terms (Probability)",
                value = 5,
                min = 0,
                max = 50
              )
            ),
            sliderInput(
              "stm_ncol_top_terms",
              "Column numbers",
              value = 2,
              min = 1,
              max = 10
            ),
            selectizeInput(
              "stm_categorical_var_2",
              "Categorical covariate(s)",
              choices = NULL,
              multiple = TRUE,
              options = list(placeholder = "Optional")
            ),
            selectizeInput(
              "stm_continuous_var_2",
              "Continuous covariate(s)",
              choices = NULL,
              multiple = TRUE,
              options = list(placeholder = "Optional")
            ),
            tags$details(
              class = "qc-options",
              tags$summary("Model options"),
              textAreaInput(
                "stm_custom_prevalence",
                label = "Prevalence formula",
                value = "",
                placeholder = "e.g., reference_type + s(year, df = 4)",
                width = "100%",
                rows = 2
              ),
              tags$p(
                class = "qc-tip",
                title = "Allowed: variable names, + * : interactions, and I(), s(), ns(), bs(), poly(), factor(), log(), sqrt().",
                "Blank uses the covariates above."
              ),
              selectInput("stm_init_type_K", "Initialization type",
                choices = c("Spectral", "LDA", "Random", "Custom"),
                selected = "Spectral"
              ),
              radioButtons("stm_gamma_prior_K", "Gamma prior",
                choices = c("Pooled", "L1"),
                selected = "Pooled"
              ),
              radioButtons("stm_kappa_prior_K", "Kappa prior",
                choices = c("L1", "Jeffreys"),
                selected = "L1"
              ),
              numericInput("stm_max_em_its_K", "Max EM iterations",
                value = 500, min = 100, max = 2000, step = 50
              )
            ),
            div(
              style = "margin-bottom: 15px;",
              actionButton("stm_run", "Run Model", class = "btn-primary btn-block")
            ),
            tags$hr(),
            tags$h5(strong("Generate topic labels using AI"), style = "color: #4269BF; margin-bottom: 10px;"),
            tags$details(
              class = "ai-provider",
              tags$summary("AI provider", tags$span(class = "ai-provider-name")),
              radioButtons(
                "stm_label_provider",
                "AI provider",
                choices = .llm_provider_choices_local,
                selected = .llm_provider_default,
                inline = FALSE
              ),
              conditionalPanel(
                condition = "input.stm_label_provider == 'openai'",
                selectizeInput(
                  "stm_label_openai_model",
                  "OpenAI model",
                  choices = c("GPT-6 Luna" = "gpt-6-luna"),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("stm_label_openai_api_key", "API key", placeholder = "sk-..."),
                conditionalPanel(
                  condition = "output.has_openai_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              ),
              conditionalPanel(
                condition = "input.stm_label_provider == 'gemini'",
                selectizeInput(
                  "stm_label_gemini_model",
                  "Gemini model",
                  choices = c("Gemini 3.5 Flash Lite (default, economy)" = "gemini-3.5-flash-lite", "Gemini 3.8 Flash" = "gemini-3.8-flash"),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("stm_label_gemini_api_key", "API key", placeholder = "AIza..."),
                conditionalPanel(
                  condition = "output.has_gemini_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              )
            ),
            tags$details(
              class = "qc-options",
              tags$summary("Prompt"),
              sliderInput(
                "stm_top_term_number_labeling",
                "Top terms for labeling",
                value = 7,
                min = 3,
                max = 15
              ),
              textAreaInput(
                "stm_system_prompt",
                "System prompt",
                value = "
  You are a highly skilled data scientist specializing in generating concise and descriptive topic labels based on provided top terms for each topic.
  Each topic consists of a list of terms ordered from most to least significant (by beta scores).
  
  Your objective is to create precise labels that capture the essence of each topic by following these guidelines:
  
  1. Use Person-First Language
     - Prioritize respectful and inclusive language.
     - Avoid terms that may be considered offensive or stigmatizing.
     - For example, use 'students with learning disabilities' instead of 'disabled students'.
     - Use 'students with visual impairments' instead of 'impaired students'
     - Use 'students with blindness' instead of 'blind students'.
  
  1. Analyze Top Terms' Significance
     - Primary Focus: Emphasize high beta-score terms as they strongly define the topic.
     - Secondary Consideration: Include lower-scoring terms if they add essential context.
  
  2. Synthesize the Topic Label
     - Clarity: Make sure the label is clear and easily understandable.
     - Conciseness: Aim for a short phrase of about 5-7 words.
     - Relevance: Reflect the collective meaning of the most influential terms.
     - Intelligent interpretation: Use your understanding to create meaningful labels that capture the topic's essence.
  
  3. Maintain Consistency
     - Capitalize the first word of all topic labels.
     - Keep formatting and terminology uniform across all labels.
     - Avoid ambiguity or generic wording that does not fit the provided top terms.
  
  4. Adhere to Style Guidelines
     - Capitalization: Use title case for labels.
     - Avoid Jargon: Maintain accessibility; only use technical terms if absolutely necessary.
     - Uniqueness: Ensure each label is distinct and does not overlap significantly with others.
  
  5. Handle Edge Cases
     - Conflicting Top Terms: If the terms suggest different directions, prioritize those with higher beta scores.
     - Low-Scoring Terms: Include them only if they add meaningful context.
  
  6. Iterative Improvement
     - If the generated label is insufficiently representative, re-check term significance and revise accordingly.
     - Always adhere to these guidelines.
  
  Example
  ----------
  Top Terms (highest to lowest beta score):
  virtual manipulatives (.035)
  manipulatives (.022)
  mathematical (.014)
  app (.013)
  solving (.013)
  learning disability (.012)
  algebra (.012)
  area (.011)
  tool (.010)
  concrete manipulatives (.010)
  
  Generated Topic Label:
  Mathematical learning tools for students with disabilities
  
  Focus on incorporating the most significant keywords while following the guidelines above to produce a concise, descriptive topic label.
  ",
                rows = 10
              ),
              textAreaInput(
                "stm_user_prompt",
                "User prompt",
                value = "You have a topic with keywords listed from most to least significant: [terms will be inserted here]. Please create a concise and descriptive label (5-7 words) that: 1. Reflects the collective meaning of these keywords. 2. Gives higher priority to the most significant terms. 3. Adheres to the style guidelines provided in the system message.",
                rows = 5
              ),
              sliderInput(
                "stm_temperature",
                "Temperature (creativity level)",
                min = 0, max = 1, value = 0.5, step = 0.1
              )
            ),
            actionButton("topic_generate_labels", "Generate Labels", class = "btn-primary btn-block", icon = .ai_mark()),
            tags$hr(),
            textInput(
              "stm_label_topics",
              "Manually label topics",
              value = "",
              placeholder = "Type labels, use comma to separate"
            )
          ),
          conditionalPanel(
            condition = "input.topic_modeling_path == 'probability' && input.conditioned3 == 6",
            uiOutput("topic_number_uiOutput"),
            sliderInput(
              "stm_top_term_number_2",
              "Top terms per topic",
              value = 5,
              min = 1,
              max = 20
            ),
            actionButton("stm_display", "Display", class = "btn-primary btn-block")
          ),
          conditionalPanel(
            condition = "input.topic_modeling_path == 'probability' && input.conditioned3 == 7",
            tags$h5(strong("Explore example documents"), style = "color: #4269BF; margin-bottom: 10px;"),
            uiOutput("quote_topic_number_uiOutput"),
            selectInput("stm_topic_texts", "Example quotes to display", choices = NULL),
            actionButton("stm_quote", "Quote", class = "btn-primary btn-block")
          ),
          conditionalPanel(
            condition = "input.topic_modeling_path == 'probability' && input.conditioned3 == 8",
            tags$h5(
              strong("Estimate Covariate Effects on Topics"),
              style = "color: #4269BF; margin-bottom: 10px;"
            ),
            tags$div(
              class = "status-step-purple",
              style = "margin-bottom: 15px;",
              tags$i(class = "fa fa-check-circle status-icon status-icon-purple"),
              "Choose covariates in Word-Topic first."
            ),
            radioButtons(
              "stm_effect_method",
              "Effect method",
              choices = c("STM (method of composition)" = "stm", "Beta regression (bounded 0-1)" = "beta"),
              selected = "stm"
            ),
            radioButtons(
              "stm_effect_interval",
              "Interval",
              choices = c("Equal-tailed" = "eti", "Highest posterior density" = "hpd"),
              selected = "eti"
            ),
            tags$p(class = "qc-tip", "Equal-tailed matches STM; HPD suits skewed proportions."),
            div(
              style = "display: flex; gap: 10px; margin-bottom: 15px;",
              div(
                style = "flex: 1;",
                actionButton("stm_effect", "Estimate", class = "btn-primary btn-block")
              ),
              div(
                style = "flex: 1;",
                downloadButton("stm_effect_download_table", class = "btn-secondary btn-block")
              )
            )
          ),
          conditionalPanel(
            condition = "input.topic_modeling_path == 'probability' && input.conditioned3 == 4 && input.searchKSubtabs == 'ai_rec'",
            tags$h5(strong("AI Configuration for K Selection"), style = "color: #4269BF; margin-bottom: 10px;"),

            tags$details(
              class = "ai-provider",
              tags$summary("AI provider", tags$span(class = "ai-provider-name")),
              radioButtons(
                "k_rec_provider",
                "AI provider",
                choices = .llm_provider_choices_local,
                selected = .llm_provider_default,
                inline = FALSE
              ),
  
              conditionalPanel(
                condition = "input.k_rec_provider == 'openai'",
                selectizeInput(
                  "k_rec_openai_model",
                  "OpenAI model",
                  choices = c("GPT-6 Luna" = "gpt-6-luna"),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("k_rec_openai_api_key", "API key", placeholder = "sk-..."),
                conditionalPanel(
                  condition = "output.has_openai_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              ),
  
              conditionalPanel(
                condition = "input.k_rec_provider == 'gemini'",
                selectizeInput(
                  "k_rec_gemini_model",
                  "Gemini model",
                  choices = c(
                    "Gemini 3.5 Flash Lite (default, economy)" = "gemini-3.5-flash-lite",
                    "Gemini 3.8 Flash" = "gemini-3.8-flash"
                  ),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("k_rec_gemini_api_key", "API key", placeholder = "AIza..."),
                conditionalPanel(
                  condition = "output.has_gemini_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              )
            ),

            tags$details(
              class = "qc-options",
              tags$summary("Prompt"),
              textAreaInput(
                "ai_system_search",
                "System prompt",
                value = "You are an expert in Structural Topic Modeling (STM) and topic model selection. Analyze the provided metrics to recommend the optimal number of topics (K).\n\nEvaluation criteria in order of importance:\n1. **Held-out likelihood**: Higher values indicate better generalization (most important for model selection)\n2. **Semantic coherence**: Higher values mean topics are more interpretable\n3. **Exclusivity**: Higher values mean topics are more distinct\n4. **Residuals**: Lower values indicate better model fit\n5. **Overall score**: A balanced metric combining all factors\n\nBest practice: Look for K values where:\n- Held-out likelihood plateaus or peaks\n- Semantic coherence and exclusivity are both reasonably high (upper-right quadrant)\n- There's an \"elbow\" in the residuals plot\n- The rate of improvement diminishes (diminishing returns)\n\nProvide a specific K recommendation with brief justification based on these metrics.",
                rows = 8
              ),
              textAreaInput(
                "ai_user_search",
                "User prompt",
                value = "Based on the Search K diagnostic plots and metrics table, what is the optimal number of topics (K)?\n\nKey observations:\n- Models with high coherence but low exclusivity may be too general\n- Models with high exclusivity but low coherence may be too specific\n- The ideal model balances both metrics while maximizing held-out likelihood\n- Consider practical interpretability: too few topics may oversimplify, too many may fragment meaningful themes\n\nPlease recommend a specific K value and explain which metrics most influenced your decision.",
                rows = 6
              )
            ),
            actionButton(
              "generate_k_recommendation",
              "Generate",
              class = "btn-primary btn-block",
              icon = .ai_mark()
            )
          ),
          conditionalPanel(
            condition = "input.topic_modeling_path == 'probability' && input.conditioned3 == 9",
            tags$h5(strong("Plot Topic Effects by Categorical Covariates"), style = "color: #4269BF; margin-bottom: 10px;"),
            tags$div(
              class = "status-step-purple",
              "Needs categorical covariates and Estimate in Effects."
            ),
            selectizeInput(
              "stm_effect_cat_btn",
              "Categorical covariate",
              choices = NULL,
              multiple = FALSE
            ),
            sliderInput(
              "stm_ncol_cat",
              "Column numbers",
              value = 2,
              min = 1,
              max = 10
            ),
            actionButton("stm_display_cat", "Display", class = "btn-primary btn-block")
          ),
          conditionalPanel(
            condition = "input.topic_modeling_path == 'probability' && input.conditioned3 == 10",
            tags$h5(strong("Plot Topic Effects by Continuous Covariates"), style = "color: #4269BF; margin-bottom: 10px;"),
            tags$div(
              class = "status-step-purple",
              "Needs continuous covariates and Estimate in Effects."
            ),
            selectizeInput(
              "stm_effect_con_btn",
              "Continuous covariate",
              choices = NULL,
              multiple = FALSE
            ),
            sliderInput(
              "stm_ncol_con",
              "Column numbers",
              value = 2,
              min = 1,
              max = 10
            ),
            actionButton("stm_display_con", "Display", class = "btn-primary btn-block")
          ),

          conditionalPanel(
            condition = "input.conditioned3 == 'ai_content'",
            tags$h5(HTML("<strong>Generate content using AI</strong>"), style = "color: #4269BF; margin-bottom: 15px;"),
            tags$div(
              class = "status-main-info",
              "Write survey items or questions from topic terms."
            ),
            selectInput(
              "content_type",
              "Content type",
              choices = c(
                "Survey item" = "survey_item",
                "Research question" = "research_question",
                "Theme description" = "theme_description",
                "Policy recommendation" = "policy_recommendation",
                "Interview question" = "interview_question",
                "Custom" = "custom"
              ),
              selected = "survey_item"
            ),
            sliderInput(
              "content_top_terms",
              "Top terms for content",
              value = 7,
              min = 3,
              max = 15
            ),
            sliderInput(
              "content_max_tokens",
              "Max tokens",
              min = 50, max = 500, value = 150, step = 25
            ),
            tags$details(
              class = "ai-provider",
              tags$summary("AI provider", tags$span(class = "ai-provider-name")),
              radioButtons(
                "content_provider",
                "AI provider",
                choices = .llm_provider_choices_local,
                selected = .llm_provider_default,
                inline = FALSE
              ),
              conditionalPanel(
                condition = "input.content_provider == 'openai'",
                selectizeInput(
                  "content_openai_model",
                  "OpenAI model",
                  choices = c("GPT-6 Luna" = "gpt-6-luna"),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("content_openai_api_key", "API key", placeholder = "sk-..."),
                conditionalPanel(
                  condition = "output.has_openai_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              ),
              conditionalPanel(
                condition = "input.content_provider == 'gemini'",
                selectizeInput(
                  "content_gemini_model",
                  "Gemini model",
                  choices = c("Gemini 3.5 Flash Lite (default, economy)" = "gemini-3.5-flash-lite", "Gemini 3.8 Flash" = "gemini-3.8-flash"),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("content_gemini_api_key", "API key", placeholder = "AIza..."),
                conditionalPanel(
                  condition = "output.has_gemini_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              )
            ),
            tags$details(
              class = "qc-options",
              tags$summary("Prompt"),
              textAreaInput(
                "content_system_prompt",
                "System prompt",
                value = "",
                rows = 8
              ),
              textAreaInput(
                "content_user_prompt",
                "User prompt",
                value = "",
                rows = 5
              ),
              sliderInput(
                "content_temperature",
                "Temperature (creativity level)",
                min = 0, max = 1, value = 0.5, step = 0.1
              )
            ),
            actionButton(
              "generate_topic_content",
              "Generate Content",
              class = "btn-primary btn-block",
              icon = .ai_mark(),
              style = "margin-top: 15px;"
            )
          ),
          conditionalPanel(
            condition = "input.topic_modeling_path == 'embedding' && input.conditioned3 == 4",
            tags$h5(HTML("<strong>Configure Embedding-Based Topic Modeling</strong>"), style = "color: #4269BF; margin-bottom: 10px;"),
            if (is_remote) div(class = "local-only-card",
                               tags$p("Embedding topic models run in the local app."),
                               tags$p(HTML(paste("Install with <code>install.packages(\"TextAnalysisR\")</code>,",
                                                 "then start with <code>TextAnalysisR::run_app()</code>.")))),
            div(hidden = if (is_remote) NA,

            selectInput(
              "embedding_backend",
              "Method",
              choices = c(
                "Emerged (Python, BERTopic)" = "python",
                "Emerged (R, no Python required)" = "r",
                "Specified (you set the number)" = "fixed"
              ),
              selected = "python"
            ),
            tags$p(
              "Emerged finds the topic count; Specified sets it.",
              style = "font-size: var(--font-size-sm); color: #475569; margin-top: -6px;"
            ),

            conditionalPanel(
              condition = "output.has_residue_texts == true",
              div(
                style = "border: 1px dashed #B4531E; background: #FBF0E9; border-radius: 5px; padding: 10px 12px; margin-bottom: 14px;",
                textOutput("residue_texts_label"),
                actionLink("clear_residue_texts", "Use the full corpus instead",
                           style = "font-size: var(--font-size-sm);")
              )
            ),

            uiOutput("embedding_topic_provider_status"),

            conditionalPanel(
              condition = "input.embedding_backend == 'python'",
              uiOutput("embedding_topic_backend_status")
            ),

            tags$details(
              class = "ai-provider",
              tags$summary("AI provider", tags$span(class = "ai-provider-name")),
              radioButtons(
                "topic_embedding_provider",
                "AI provider",
                choices = .embed_provider_choices,
                selected = .embed_provider_default,
                inline = FALSE
              ),
  
              conditionalPanel(
                condition = "input.topic_embedding_provider == 'sentence-transformers'",
                selectizeInput(
                  "topic_embedding_st_model",
                  "Model",
                  choices = c(
                    "all-MiniLM-L6-v2 (fast)" = "all-MiniLM-L6-v2",
                    "all-mpnet-base-v2 (higher quality)" = "all-mpnet-base-v2",
                    "BGE Small EN v1.5 (fast, strong retrieval)" = "BAAI/bge-small-en-v1.5",
                    "BGE Base EN v1.5 (BERTopic-optimized)" = "BAAI/bge-base-en-v1.5",
                    "E5 Base v2 (instructor-tuned)" = "intfloat/e5-base-v2",
                    "Nomic Embed Text v2 (multilingual)" = "nomic-ai/nomic-embed-text-v2-moe",
                    "GTE Multilingual Base (fast, multilingual)" = "Alibaba-NLP/gte-multilingual-base"
                  ),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                tags$p(
                  class = "qc-tip",
                  "Requires Python and sentence-transformers."
                )
              ),
  
              conditionalPanel(
                condition = "input.topic_embedding_provider == 'openai'",
                selectizeInput(
                  "topic_embedding_openai_model",
                  "OpenAI model",
                  choices = c(
                    "Text Embedding 3 Small (default)" = "text-embedding-3-small",
                    "Text Embedding 3 Large (higher quality)" = "text-embedding-3-large"
                  ),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("topic_embedding_openai_api_key", "API key", placeholder = "sk-..."),
                conditionalPanel(
                  condition = "output.has_openai_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              ),
  
              conditionalPanel(
                condition = "input.topic_embedding_provider == 'gemini'",
                selectizeInput(
                  "topic_embedding_gemini_model",
                  "Gemini model",
                  choices = c("Gemini Embedding 001" = "gemini-embedding-001"),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("topic_embedding_gemini_api_key", "API key", placeholder = "AIza..."),
                conditionalPanel(
                  condition = "output.has_gemini_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              )
            ),

            conditionalPanel(
              condition = "input.embedding_backend == 'python'",
              sliderInput(
                "embedding_umap_neighbors",
                "Neighbors",
                value = 15,
                min = 5,
                max = 50
              ),
              sliderInput(
                "embedding_umap_n_components",
                "UMAP dimensions",
                value = 5,
                min = 2,
                max = 50
              ),
              sliderInput(
                "embedding_umap_min_dist",
                "Min distance (0.0 = tight clusters for topic modeling)",
                value = 0.0,
                min = 0.0,
                max = 0.99,
                step = 0.01
              ),
              selectInput(
                "embedding_umap_metric",
                "Distance metric",
                choices = c(
                  "Cosine (recommended for text)" = "cosine",
                  "Euclidean" = "euclidean"
                ),
                selected = "cosine"
              ),
              sliderInput(
                "embedding_min_topic_size",
                "Min cluster size",
                value = 10,
                min = 2,
                max = 50
              ),
              selectInput(
                "embedding_cluster_selection",
                "Cluster selection method",
                choices = c(
                  "EOM (broader topics, default)" = "eom",
                  "Leaf (smaller, focused topics)" = "leaf"
                ),
                selected = "eom"
              ),
              checkboxInput(
                "embedding_reduce_outliers",
                "Reassign outliers to the nearest topic",
                value = FALSE
              ),
              conditionalPanel(
                condition = "input.embedding_reduce_outliers",
                selectInput(
                  "embedding_outlier_strategy",
                  "Reassign by",
                  choices = c(
                    "c-TF-IDF (topic words)" = "c-tf-idf",
                    "Embeddings (meaning)" = "embeddings",
                    "Topic distributions" = "distributions",
                    "HDBSCAN probabilities" = "probabilities"
                  ),
                  selected = "c-tf-idf"
                ),
                sliderInput(
                  "embedding_outlier_threshold",
                  "Minimum similarity to reassign (0 = reassign all)",
                  value = 0,
                  min = 0,
                  max = 1,
                  step = 0.05
                )
              ),
              numericInput(
                "embedding_min_samples",
                "HDBSCAN min samples (blank = same as min cluster size; lower leaves fewer outliers)",
                value = NA,
                min = 1,
                step = 1
              ),
              checkboxInput(
                "embedding_stop_words",
                "Remove English stop words from topic keywords",
                value = FALSE
              ),
              numericInput(
                "embedding_seed",
                "Seed",
                value = 123,
                min = 1,
                step = 1
              )
            ),

            conditionalPanel(
              condition = "input.embedding_backend == 'r'",
              selectInput(
                "embedding_dimred_method",
                "Dimensionality reduction",
                choices = c(
                  "UMAP" = "umap",
                  "t-SNE" = "tsne",
                  "PCA" = "pca"
                ),
                selected = "umap"
              ),

              conditionalPanel(
                condition = "input.embedding_dimred_method == 'umap'",
                sliderInput(
                  "embedding_r_umap_neighbors",
                  "Neighbors",
                  value = 15,
                  min = 5,
                  max = 50
                ),
                sliderInput(
                  "embedding_r_umap_n_components",
                  "UMAP dimensions",
                  value = 5,
                  min = 2,
                  max = 50
                ),
                sliderInput(
                  "embedding_r_umap_min_dist",
                  "Min distance (0.0 = tight clusters for topic modeling)",
                  value = 0.0,
                  min = 0.0,
                  max = 0.5,
                  step = 0.01
                ),
                selectInput(
                  "embedding_r_umap_metric",
                  "Distance metric",
                  choices = c(
                    "Cosine (recommended for text)" = "cosine",
                    "Euclidean" = "euclidean"
                  ),
                  selected = "cosine"
                )
              ),

              conditionalPanel(
                condition = "input.embedding_dimred_method == 'tsne'",
                sliderInput(
                  "embedding_tsne_perplexity",
                  "Perplexity",
                  value = 30,
                  min = 5,
                  max = 100
                )
              ),

              conditionalPanel(
                condition = "input.embedding_dimred_method == 'pca'",
                sliderInput(
                  "embedding_pca_dims",
                  "Components",
                  value = 50,
                  min = 10,
                  max = 200
                )
              ),

              selectInput(
                "embedding_method_r",
                "Clustering method",
                choices = c(
                  "DBSCAN (density-based)" = "dbscan",
                  "HDBSCAN" = "hdbscan"
                ),
                selected = "dbscan"
              ),

              conditionalPanel(
                condition = "input.embedding_method_r == 'dbscan'",
                sliderInput(
                  "embedding_dbscan_eps",
                  "Epsilon",
                  value = 0.5,
                  min = 0.1,
                  max = 2.0,
                  step = 0.1
                ),
                sliderInput(
                  "embedding_dbscan_minpts",
                  "Min points",
                  value = 5,
                  min = 2,
                  max = 20
                )
              ),

              conditionalPanel(
                condition = "input.embedding_method_r == 'hdbscan'",
                sliderInput(
                  "embedding_r_min_cluster_size",
                  "Min cluster size",
                  value = 5,
                  min = 2,
                  max = 50
                )
              ),

              checkboxInput(
                "embedding_r_reduce_outliers",
                "Reduce outliers",
                value = TRUE
              )
            ),

            conditionalPanel(
              condition = "input.embedding_backend == 'fixed'",
              numericInput(
                "embedding_fixed_n_topics",
                "Number of topics",
                value = 10,
                min = 2,
                max = 50,
                step = 1
              ),
              selectInput(
                "embedding_fixed_clustering",
                "Clustering algorithm",
                choices = c(
                  "K-means" = "kmeans",
                  "Hierarchical" = "hierarchical"
                ),
                selected = "kmeans"
              ),
              sliderInput(
                "embedding_fixed_min_topic_size",
                "Min topic size",
                value = 3,
                min = 2,
                max = 50
              ),

              conditionalPanel(
                condition = "output.has_semantic_cluster_count == true",
                actionLink("embedding_use_cluster_count",
                           textOutput("semantic_cluster_count_label", inline = TRUE)),
                tags$p("Carries the group count found in Semantic Analysis.",
                       style = "font-size: var(--font-size-sm); color: #475569; margin-top: 2px;")
              )
            ),

            actionButton("embedding_run", "Run Model", class = "btn-primary btn-block"),
            tags$hr(),
            actionButton("embedding_stability", "Check Stability", class = "btn-default btn-block"),
            tags$p("Refits with five seeds on the same embeddings.", class = "qc-tip")),

            conditionalPanel(
              condition = "output.has_embedding_categories == true",
              tags$hr(style = "margin: 16px 0 12px;"),
              tags$label("Confirm categories", class = "control-label"),
              tags$p("Checks cluster separation, not codes.",
                     style = "font-size: var(--font-size-sm); color: #475569; margin-top: 2px;"),
              selectInput(
                "confirm_balance",
                "Balance categories",
                choices = c("No" = "none", "Downsample" = "downsample"),
                selected = "none"
              ),
              actionButton("confirm_categories", "Confirm Categories",
                           class = "btn-primary btn-block"),
              uiOutput("confirm_categories_result")
            )
          ),

          conditionalPanel(
            condition = "input.topic_modeling_path == 'embedding' && input.conditioned3 == 5",
            uiOutput("embedding_topics_info"),
            actionButton("embedding_display", "Display", class = "btn-primary btn-block")
          ),

          conditionalPanel(
            condition = "input.topic_modeling_path == 'embedding' && input.conditioned3 == 6",
            selectInput(
              "embedding_viz_type",
              "Visualization type",
              choices = c(
                "Topic distribution" = "distribution",
                "Document clusters" = "documents",
                "Topic similarity heatmap" = "heatmap",
                "Intertopic distance" = "distance"
              ),
              selected = "distribution"
            )
          ),

          conditionalPanel(
            condition = "input.topic_modeling_path == 'embedding' && input.conditioned3 == 7",
            sliderInput(
              "embedding_quote_number",
              "Quotes to display",
              value = 3,
              min = 1,
              max = 10
            ),
            selectInput(
              "embedding_quote_topic",
              "Topic",
              choices = NULL
            ),
            actionButton("embedding_quote", "Quote", class = "btn-primary btn-block")
          )






        ),
        mainPanel(
          width = 9,
          tabsetPanel(
            id = "conditioned3",
            tabPanel(
              "Setup",
              value = 4,
              tags$details(
                class = "qc-options plot-size",
                tags$summary("Plot size"),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "height_search_k",
                      post = " px",
                      label = "Height",
                      min = 200,
                      max = 4000,
                      step = 5,
                      value = 600
                    )
                  ),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "width_search_k",
                      post = " px",
                      label = "Width",
                      min = 500,
                      max = 3000,
                      step = 5,
                      value = 1000
                    )
                  )
              ),
              conditionalPanel(
                condition = "output.has_search_k_results == true",
                tabsetPanel(
                  id = "searchKSubtabs",
                  tabPanel(
                    "Diagnostic Plots",
                    icon = icon("chart-line"),
                    value = "diagnostic",
                    br(),
                    uiOutput("topic_search_message"),
                    br(),
                    fluidRow(
                      column(6, uiOutput("quality_metrics_semcoh_uiOutput")),
                      column(6, uiOutput("quality_metrics_residual_uiOutput"))
                    ),
                    fluidRow(
                      column(6, uiOutput("quality_metrics_heldout_uiOutput")),
                      column(6, uiOutput("quality_metrics_lbound_uiOutput"))
                    )
                  ),
                  tabPanel(
                    "Quality Comparison",
                    icon = icon("table"),
                    value = "quality",
                    br(),
                    tags$p("Overall score = coherence + exclusivity + held-out likelihood - residuals (z-scores). Higher is better.",
                           class = "qc-tip"),
                    br(),
                    DT::dataTableOutput("quality_summary_table")
                  ),
                  tabPanel(
                    "Coherence vs Exclusivity",
                    icon = icon("chart-simple"),
                    value = "comparison",
                    br(),
                    uiOutput("model_comparison_plot_uiOutput")
                  ),
                  tabPanel(
                    "AI Recommendation",
                    icon = .ai_mark(),
                    value = "ai_rec",
                    br(),
                    conditionalPanel(
                      condition = "output.has_ai_recommendation == false",
                      .tab_placeholder(
                        tags$i("✦", class = "icon-ai", `aria-hidden` = "true",
                               style = "font-style: normal; font-size: 48px; opacity: 0.35; margin-bottom: 20px; display: block;"),
                        "Click ",
                        .hl("'Generate'"),
                        " in the sidebar for a suggested topic number"
                      )
                    ),
                    uiOutput("ai_recommendation_output"),
                    br(),
                    DT::dataTableOutput("ai_recommendation_table")
                  )
                )
              ),
              conditionalPanel(
                condition = "output.has_search_k_results == false && input.topic_modeling_path == 'probability'",
                .tab_placeholder(
                  "search-plus",
                  "Set the K range and click ",
                  .hl("'Search K'"),
                  "."
                )
              ),
              conditionalPanel(
                condition = "output.has_word_topic_results == false && input.topic_modeling_path == 'embedding'",
                if (is_remote) .tab_placeholder("laptop", "Embedding topic models run in the local app.")
                else .tab_placeholder(
                  "cogs",
                  "Click ",
                  .hl("'Run Model'"),
                  " to find topics"
                )
              )
            ),
            tabPanel(
              "Word-Topic",
              value = 5,
              tags$details(
                class = "qc-options plot-size",
                tags$summary("Plot size"),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "height",
                      post = " px",
                      label = "Height",
                      min = 200,
                      max = 4000,
                      step = 5,
                      value = 1000
                    )
                  ),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "width",
                      post = " px",
                      label = "Width",
                      min = 500,
                      max = 3000,
                      step = 5,
                      value = 1000
                    )
                  )
              ),
              tags$style(
                HTML(
                  ".plot-container {
                                max-height: 4000px;
                                max-width: 3000px;
                                overflow: auto; }"
                )
              ),
              conditionalPanel(
                condition = "output.has_word_topic_results == true",
                uiOutput("topic_term_message"),
                uiOutput("topic_term_plot_uiOutput"),
                uiOutput("topic_term_table_uiOutput"),
                br()
              ),
              conditionalPanel(
                condition = "output.has_word_topic_results == false && input.topic_modeling_path == 'probability'",
                .tab_placeholder(
                  "project-diagram",
                  "Click ",
                  .hl("'Run Model'"),
                  " to see topic terms"
                )
              ),
              conditionalPanel(
                condition = "output.has_word_topic_results == false && input.topic_modeling_path == 'embedding'",
                .tab_placeholder(
                  "project-diagram",
                  "Run model,
                  then click ",
                  .hl("'Display'"),
                  " to view topic keywords"
                )
              )
            ),
            tabPanel(
              "Generation",
              value = "ai_content",
              div(
                style = "padding: 20px;",

                conditionalPanel(
                  condition = "output.has_generated_content == true",
                  DT::dataTableOutput("generated_content_table"),
                  br(),
                  downloadButton("download_generated_content", "Download", title = "Download CSV")
                ),
                conditionalPanel(
                  condition = "output.has_generated_content == false",
                  .tab_placeholder(
                    tags$i(class = "fas fa-file-alt", style = "font-size: 48px; color: #CBD5E1; margin-bottom: 20px; display: block;"),
                    "Run a topic model, then click ", .hl("'Generate Content'"), ".",
                    width = NULL
                  )
                )
              )
            ),

            tabPanel(
              "Document-Topic",
              value = 6,
              tags$details(
                class = "qc-options plot-size",
                tags$summary("Plot size"),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "height_topic_prevalence",
                      post = " px",
                      label = "Height",
                      min = 200,
                      max = 4000,
                      step = 5,
                      value = 500
                    )
                  ),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "width_topic_prevalence",
                      post = " px",
                      label = "Width",
                      min = 500,
                      max = 3000,
                      step = 5,
                      value = 1000
                    )
                  )
              ),
              tags$style(
                HTML(
                  ".plot-container {
                                max-height: 4000px;
                                max-width: 3000px;
                                overflow: auto; }"
                )
              ),
              conditionalPanel(
                condition = "output.has_document_topic_results == true",
                uiOutput("topic_prevalence_plot_uiOutput"),
                uiOutput("topic_prevalence_table_uiOutput")
              ),
              conditionalPanel(
                condition = "output.has_document_topic_results == false && input.topic_modeling_path == 'probability'",
                .tab_placeholder(
                  "file-alt",
                  "Run the model in ",
                  .hl("Word-Topic"),
                  " first"
                )
              ),
              conditionalPanel(
                condition = "output.has_document_topic_results == false && input.topic_modeling_path == 'embedding'",
                .tab_placeholder(
                  "file-alt",
                  "Run the model in ",
                  .hl("Word-Topic"),
                  " first"
                )
              )
            ),
            tabPanel(
              "Quotes",
              value = 7,
              conditionalPanel(
                condition = "output.has_quotes == true && input.topic_modeling_path == 'probability'",
                DT::dataTableOutput("quote_table")
              ),
              conditionalPanel(
                condition = "output.has_quotes == true && input.topic_modeling_path == 'embedding'",
                DT::dataTableOutput("embedding_quote_table")
              ),
              conditionalPanel(
                condition = "output.has_quotes == false",
                .tab_placeholder(
                  "quote-right",
                  "Run the model, then pick a topic to see ",
                  .hl("quotes")
                )
              )
            ),
            tabPanel(
              "Effects",
              value = 8,
              conditionalPanel(
                condition = "output.has_effect_estimates == true",
                DT::dataTableOutput("effect_table")
              ),
              conditionalPanel(
                condition = "output.has_effect_estimates == false",
                .tab_placeholder(
                  "calculator",
                  "Click ",
                  .hl("'Estimate'"),
                  " to see effects"
                )
              )
            ),
            tabPanel(
              "Categorical",
              value = 9,
              tags$details(
                class = "qc-options plot-size",
                tags$summary("Plot size"),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "height_cat_plot",
                      post = " px",
                      label = "Height",
                      min = 200,
                      max = 4000,
                      step = 5,
                      value = 500
                    )
                  ),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "width_cat_plot",
                      post = " px",
                      label = "Width",
                      min = 500,
                      max = 3000,
                      step = 5,
                      value = 1000
                    )
                  )
              ),
              tags$style(
                HTML(
                  ".plot-container {
                                max-height: 4000px;
                                max-width: 3000px;
                                overflow: auto; }"
                )
              ),
              conditionalPanel(
                condition = "output.has_categorical_plot == true",
                uiOutput("cat_plot_uiOutput"),
                br(),
                uiOutput("cat_table_uiOutput")
              ),
              conditionalPanel(
                condition = "output.has_categorical_plot == false",
                .tab_placeholder(
                  "chart-bar",
                  "Estimate effects, then click ", .hl("'Display'"), " to plot topics by category"
                )
              )
            ),
            tabPanel(
              "Continuous",
              value = 10,
              tags$details(
                class = "qc-options plot-size",
                tags$summary("Plot size"),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "height_con_plot",
                      post = " px",
                      label = "Height",
                      min = 200,
                      max = 4000,
                      step = 5,
                      value = 500
                    )
                  ),
                  div(
                    style = "display:inline-block",
                    sliderInput(
                      inputId = "width_con_plot",
                      post = " px",
                      label = "Width",
                      min = 500,
                      max = 3000,
                      step = 5,
                      value = 1000
                    )
                  )
              ),
              tags$style(
                HTML(
                  ".plot-container {
                                max-height: 4000px;
                                max-width: 3000px;
                                overflow: auto; }"
                )
              ),
              conditionalPanel(
                condition = "output.has_continuous_plot == true",
                uiOutput("con_plot_uiOutput"),
                br(),
                uiOutput("con_table_uiOutput")
              ),
              conditionalPanel(
                condition = "output.has_continuous_plot == false",
                .tab_placeholder(
                  "chart-line",
                  "Estimate effects, then click ", .hl("'Display'"), " to plot topic trends"
                )
              )
            )
          )
        )
      )
}

lexical_analysis_ui_content <- function() {
      sidebarLayout(
        sidebarPanel(
          width = 3,
          class = "sidebar-panel",
          conditionalPanel(
            condition = "input.conditioned2 == 1 && input.linguistic_subtabs == 'lemmas'",
            tags$h5(
              HTML("<strong>Linguistic Analysis</strong> <a href='https://spacy.io/usage/linguistic-features#lemmatization' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"),
              tags$span("OPTIONAL", style = "display: inline-block; background-color: #6c757d; color: white; padding: 2px 8px; border-radius: 3px; font-size: var(--font-size-sm); margin: 4px 0 6px 8px;"),
              style = "color: #4269BF; margin-bottom: 10px;"
            ),
            selectInput(
              "spacy_model",
              "Language model",
              choices = .spacy_models,
              selected = "en_core_web_sm"
            ),
            uiOutput("spacy_model_status"),
            div(
              style = "display: flex; gap: 10px; margin-bottom: 15px;",
              div(
                style = "flex: 1;",
                actionButton("lemma", "Apply", class = "btn-primary btn-block")
              ),
              div(
                style = "flex: 1;",
                actionButton("skip", "Skip", class = "btn-secondary btn-block")
              )
            )
          ),
          conditionalPanel(
            condition = "input.conditioned2 == 1 && input.linguistic_subtabs == 'pos'",
            tags$div(
              style = "display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;",
              tags$h5(HTML("<strong>Part-of-Speech Configuration</strong> <a href='https://universaldependencies.org/u/pos/' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin: 0;"),
              actionLink("showPOSInfo", icon("info-circle"),
                        style = "color: #4269BF; font-size: 16px;",
                        title = "POS tags guide",
                        `aria-label` = "POS tags guide")
            ),
            selectizeInput(
              "pos_filter",
              "Filter by POS tag",
              choices = NULL,
              selected = NULL,
              multiple = TRUE,
              options = list(
                placeholder = "All POS tags (optional)"
              )
            ),
            sliderInput(
              "pos_top_n",
              "Top tags to display",
              value = 15,
              min = 1,
              max = 20,
              step = 1
            ),
            uiOutput("spacy_mode_ui"),
            checkboxInput(
              "include_dependency",
              "Show dependency relations",
              value = FALSE
            ),
            div(
              style = "display: flex; gap: 10px; margin-bottom: 15px;",
              div(
                style = "flex: 1;",
                actionButton("apply_pos", "Apply", class = "btn-primary btn-block")
              ),
              div(
                style = "flex: 1;",
                actionButton("generate_pos_report", "Report", class = "btn-primary btn-block", icon = icon("file-alt"))
              )
            )
          ),
          # Morphological Features sidebar
          conditionalPanel(
            condition = "input.conditioned2 == 1 && input.linguistic_subtabs == 'morphology'",
            div(
              style = "display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;",
              tags$h5(HTML("<strong>Morphology Analysis</strong>"), style = "color: #4269BF; margin: 0;"),
              actionLink("showMorphInfo", icon("info-circle"),
                         style = "color: #4269BF; font-size: 16px;",
                         title = "Morphology guide",
                         `aria-label` = "Morphology guide")
            ),
            tags$p(
              "Run POS Tags first.",
              style = "font-size: 16px; color: #475569; margin-bottom: 10px;"
            ),
            uiOutput("morph_status_ui"),
            checkboxGroupInput(
              "morph_features",
              NULL,
              choices = c(
                "Number (Sing/Plur)" = "Number",
                "Tense (Past/Pres/Fut)" = "Tense",
                "Verb Form (Fin/Inf/Part)" = "VerbForm",
                "Person (1/2/3)" = "Person",
                "Case (Nom/Acc/Gen)" = "Case",
                "Mood (Ind/Imp/Sub)" = "Mood",
                "Aspect (Perf/Imp/Prog)" = "Aspect"
              ),
              selected = c("Number", "Tense", "VerbForm", "Person")
            ),
            actionButton(
              "analyze_morphology",
              "Analyze Morphology",
              class = "btn-primary btn-block",
              icon = icon("language")
            )
          ),
          # Dependency Parsing sidebar
          conditionalPanel(
            condition = "input.conditioned2 == 1 && input.linguistic_subtabs == 'dependencies'",
            div(
              style = "display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;",
              tags$h5(HTML("<strong>Dependency Parsing</strong> <a href='https://universaldependencies.org/u/dep/' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin: 0;"),
              actionLink("showDepInfo", icon("info-circle"),
                         style = "color: #4269BF; font-size: 16px;",
                         title = "Dependency guide",
                         `aria-label` = "Dependency relations guide")
            )
          ),
          conditionalPanel(
            condition = "input.conditioned2 == 2",
            tags$h5(strong("Word Frequency by Variable"), style = "color: #4269BF; margin-bottom: 10px;"),
            selectizeInput(
              "continuous_var_3",
              "Continuous variable",
              choices = NULL,
              multiple = FALSE
            ),
            selectizeInput(
              "type_terms",
              "Terms",
              choices = NULL,
              options = list(maxItems = 20, multiple = TRUE, placeholder = "Select or type terms")
            ),
            actionButton("plot_term", "Plot Terms", class = "btn-primary btn-block")
          ),
          conditionalPanel(
            condition = "input.conditioned2 == 4",
            tags$div(
              style = "display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;",
              tags$h5(HTML("<strong>Lexical Diversity Analysis</strong> <a href='https://github.com/quanteda/quanteda.textstats' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px; color: #4269BF;'>Source</a>"), style = "color: #4269BF; margin: 0;"),
              actionLink("showLexDivMetricsInfo", icon("info-circle"),
                        style = "color: #4269BF; font-size: 16px;",
                        title = "Diversity metrics guide",
                        `aria-label` = "Lexical diversity metric descriptions")
            ),
            selectizeInput(
              "lexdiv_doc_id_var",
              "Document ID variable",
              choices = NULL,
              selected = "",
              options = list(
                allowEmptyOption = TRUE,
                persist = TRUE,
                placeholder = "Optional"
              )
            ),
            br(),
            checkboxGroupInput(
              "lexdiv_metrics",
              "Metrics to calculate",
              choices = c(
                "MTLD (Most Recommended)" = "MTLD",
                "MATTR (Recommended)" = "MATTR",
                "MSTTR (Mean Segmental TTR)" = "MSTTR",
                "TTR (Type-Token Ratio)" = "TTR",
                "CTTR (Corrected TTR)" = "CTTR",
                "Herdan's C" = "C",
                "Guiraud's R" = "R",
                "Maas" = "Maas",
                "Yule's K" = "K",
                "Simpson's D" = "D"
              ),
              selected = c("MTLD", "MATTR")
            ),
            actionButton("run_lexdiv_analysis", "Analyze", class = "btn-primary btn-block")
          ),
          conditionalPanel(
            condition = "input.conditioned2 == 5",
            tags$div(
              style = "display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;",
              tags$h5(HTML("<strong>Readability Analysis</strong> <a href='https://github.com/quanteda/quanteda.textstats' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin: 0;"),
              actionLink("showReadabilityMetricsInfo", icon("info-circle"),
                        style = "color: #4269BF; font-size: 16px;",
                        title = "Readability metrics guide",
                        `aria-label` = "Readability metric descriptions")
            ),
            selectizeInput(
              "readability_doc_id_var",
              "Document ID variable",
              choices = NULL,
              selected = "",
              options = list(
                allowEmptyOption = TRUE,
                persist = TRUE,
                placeholder = "Optional"
              )
            ),
            br(),
            uiOutput("readability_text_source_ui"),
            tags$p(
              "Best for full sentences, not titles or keywords.",
              style = "font-size: var(--font-size-sm); color: #475569; margin-top: -5px; margin-bottom: 10px;"
            ),
            checkboxGroupInput(
              "readability_metrics",
              "Metrics to calculate",
              choices = c(
                "Flesch Reading Ease" = "flesch",
                "Flesch-Kincaid Grade" = "flesch_kincaid",
                "Gunning Fog" = "gunning_fog",
                "SMOG" = "smog",
                "Automated Readability Index" = "ari",
                "Coleman-Liau" = "coleman_liau"
              ),
              selected = c("flesch", "flesch_kincaid", "gunning_fog")
            ),
            tags$hr(),
            tags$h5(strong("Visualization Options"), style = "color: #4269BF; margin-top: 10px; margin-bottom: 10px;"),
            radioButtons(
              "readability_view_type",
              "View",
              choices = c(
                "Overall distribution" = "distribution",
                "Group comparison" = "group",
                "Top documents" = "document"
              ),
              selected = "distribution"
            ),
            conditionalPanel(
              condition = "input.readability_view_type == 'group'",
              selectizeInput(
                "readability_group_var",
                "Group by",
                choices = NULL,
                selected = NULL,
                multiple = FALSE
              )
            ),
            conditionalPanel(
              condition = "input.readability_view_type == 'document'",
              sliderInput(
                "readability_top_n",
                "Number of documents",
                value = 15,
                min = 1,
                max = 30,
                step = 1
              )
            ),
            actionButton("run_readability_analysis", "Analyze", class = "btn-primary btn-block")
          ),
          conditionalPanel(
            condition = "input.conditioned2 == 3",
            tags$h5(HTML("<strong>Keyword Extraction</strong> <a href='https://quanteda.io/reference/dfm_tfidf.html' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin-bottom: 10px;"),
            conditionalPanel(
              condition = "input.keywords_subtabs == 'tfidf'",
              sliderInput(
                "tfidf_top_n",
                "Number of keywords",
                value = 20,
                min = 1,
                max = 50,
                step = 1
              ),
              checkboxInput(
                "tfidf_normalize",
                "Normalize TF-IDF scores",
                value = TRUE
              ),
              tags$p(
                "Scales scores to 0-1 range.",
                style = "font-size: 16px; color: #475569; margin-top: -5px; margin-bottom: 10px;"
              )
            ),
            conditionalPanel(
              condition = "input.keywords_subtabs == 'keyness'",
              sliderInput(
                "keyness_top_n",
                "Number of keywords",
                value = 15,
                min = 1,
                max = 30,
                step = 1
              ),
              selectizeInput(
                "tfidf_group_var",
                "Compare groups (for keyness)",
                choices = NULL,
                multiple = FALSE,
                options = list(placeholder = "Select grouping variable")
              ),
              uiOutput("keyness_target_ui"),
              selectInput(
                "keyness_rank_by",
                "Rank by",
                choices = c("Log Ratio (effect size)" = "log_ratio", "G² (significance)" = "score"),
                selected = "log_ratio"
              ),
              checkboxInput("keyness_significant_only", "Only adjusted p < .05", value = TRUE),
              tags$p(
                "Words used more in one group.",
                style = "font-size: 16px; color: #475569; margin-top: -5px; margin-bottom: 10px;"
              )
            ),
            conditionalPanel(
              condition = "input.keywords_subtabs == 'comparison'",
              sliderInput(
                "comparison_top_n",
                "Keywords to display",
                value = 10,
                min = 1,
                max = 20,
                step = 1
              )
            ),
            actionButton("run_keyword_extraction", "Extract", class = "btn-primary btn-block")
          ),
          # Log Odds Ratio Analysis sidebar
          conditionalPanel(
            condition = "input.conditioned2 == 6",
            tags$h5(HTML("<strong>Log Odds Ratio Analysis</strong>"), style = "color: #4269BF; margin-bottom: 10px;"),
            tags$p(
              "Words distinctive to each category.",
              style = "font-size: 16px; color: #475569; margin-bottom: 10px;"
            ),
            selectizeInput(
              "log_odds_group_var",
              "Categorical variable",
              choices = NULL,
              multiple = FALSE,
              options = list(placeholder = "Select category variable")
            ),
            radioButtons(
              "log_odds_method",
              "Method",
              choices = c(
                "Weighted (Fightin' Words)" = "weighted",
                "Simple (Laplace smoothing)" = "simple"
              ),
              selected = "weighted"
            ),
            conditionalPanel(
              condition = "input.log_odds_method == 'simple'",
              radioButtons(
                "log_odds_comparison_mode",
                "Comparison mode",
                choices = c(
                  "Binary (2 categories)" = "binary",
                  "Pairwise (all pairs)" = "pairwise"
                ),
                selected = "binary"
              )
            ),
            conditionalPanel(
              condition = "input.log_odds_method == 'simple' && input.log_odds_comparison_mode == 'binary'",
              selectizeInput(
                "log_odds_reference",
                "Reference category",
                choices = NULL,
                multiple = FALSE,
                options = list(placeholder = "First category")
              )
            ),
            sliderInput(
              "log_odds_top_n",
              "Top terms per direction",
              value = 10,
              min = 1,
              max = 25,
              step = 1
            ),
            sliderInput(
              "log_odds_min_count",
              "Minimum word count",
              value = 5,
              min = 1,
              max = 20,
              step = 1
            ),
            actionButton("run_log_odds", "Calculate", class = "btn-primary btn-block", icon = icon("balance-scale"))
          ),
          # Lexical Dispersion sidebar
          conditionalPanel(
            condition = "input.conditioned2 == 7",
            tags$h5(HTML("<strong>Lexical Dispersion</strong>"), style = "color: #4269BF; margin-bottom: 10px;"),
            tags$p(
              "Where terms appear across documents.",
              style = "font-size: 16px; color: #475569; margin-bottom: 10px;"
            ),
            uiOutput("dispersion_terms_note"),
            selectizeInput(
              "dispersion_terms",
              "Terms",
              choices = NULL,
              multiple = TRUE,
              options = list(
                placeholder = "Type or select terms",
                maxItems = 10,
                create = TRUE
              )
            ),
            radioButtons(
              "dispersion_scale",
              "Position scale",
              choices = c(
                "Relative (0-1)" = "relative",
                "Absolute (token position)" = "absolute"
              ),
              selected = "relative"
            ),
            checkboxInput(
              "dispersion_show_metrics",
              "Show dispersion metrics",
              value = TRUE
            ),
            actionButton("run_dispersion", "Analyze", class = "btn-primary btn-block", icon = icon("chart-line"))
          ),
          conditionalPanel(
            condition = "input.conditioned2 == 1 && input.linguistic_subtabs == 'dependencies'",
            selectizeInput(
              "dep_doc_id_var",
              "Document ID variable",
              choices = NULL,
              selected = "",
              options = list(
                allowEmptyOption = TRUE,
                persist = TRUE,
                placeholder = "Optional"
              )
            )
          ),
          conditionalPanel(
            condition = "input.conditioned2 == 1 && input.linguistic_subtabs == 'ner'",
            selectizeInput(
              "ner_doc_id_var",
              "Document ID variable",
              choices = NULL,
              selected = "",
              options = list(
                allowEmptyOption = TRUE,
                persist = TRUE,
                placeholder = "Optional"
              )
            )
          ),
          conditionalPanel(
            condition = "input.conditioned2 == 1 && input.linguistic_subtabs == 'ner'",
            tags$div(
              style = "margin-bottom: 15px;",
              tags$h5(
                HTML("<strong>spaCy NER Labels</strong>"),
                actionLink("showNERInfo", icon("info-circle"),
                          style = "color: #4269BF; font-size: 16px; margin-left: 8px;",
                          title = "Entity guide"),
                style = "color: #4269BF; margin-bottom: 10px;"
              ),
              div(
                style = "max-height: 300px; overflow-y: auto;",
                tags$details(
                  style = "margin-bottom: 6px; background: #f8f9fa; padding: 6px; border-radius: 4px;",
                  tags$summary(style = "cursor: pointer; font-weight: 600; font-size: 16px;", "People & Places"),
                  div(
                    style = "padding: 8px 0 0 8px;",
                    checkboxGroupInput("ner_named", HTML("<span class='sr-only'>Named entities</span>"), inline = FALSE,
                      choiceNames = list(
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change PERSON color' data-entity='PERSON' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>PERSON</span> <span style='color:#475569;'>- People, including fictional</span>", .entity_colors[["PERSON"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change NORP color' data-entity='NORP' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>NORP</span> <span style='color:#475569;'>- Nationalities, religious/political groups</span>", .entity_colors[["NORP"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change ORG color' data-entity='ORG' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>ORG</span> <span style='color:#475569;'>- Companies, agencies, institutions</span>", .entity_colors[["ORG"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change GPE color' data-entity='GPE' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>GPE</span> <span style='color:#475569;'>- Countries, cities, states</span>", .entity_colors[["GPE"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change LOC color' data-entity='LOC' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>LOC</span> <span style='color:#475569;'>- Non-GPE locations, mountains, water bodies</span>", .entity_colors[["LOC"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change FAC color' data-entity='FAC' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>FAC</span> <span style='color:#475569;'>- Buildings, airports, highways, bridges</span>", .entity_colors[["FAC"]]))
                      ),
                      choiceValues = c("PERSON", "NORP", "ORG", "GPE", "LOC", "FAC"),
                      selected = c("PERSON", "NORP", "ORG", "GPE", "LOC", "FAC")
                    )
                  )
                ),
                tags$details(
                  style = "margin-bottom: 6px; background: #f8f9fa; padding: 6px; border-radius: 4px;",
                  tags$summary(style = "cursor: pointer; font-weight: 600; font-size: 16px;", "Objects & Events"),
                  div(
                    style = "padding: 8px 0 0 8px;",
                    checkboxGroupInput("ner_objects", HTML("<span class='sr-only'>Object and event entities</span>"), inline = FALSE,
                      choiceNames = list(
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change PRODUCT color' data-entity='PRODUCT' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>PRODUCT</span> <span style='color:#475569;'>- Objects, vehicles, foods, etc.</span>", .entity_colors[["PRODUCT"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change EVENT color' data-entity='EVENT' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>EVENT</span> <span style='color:#475569;'>- Named hurricanes, battles, wars, sports</span>", .entity_colors[["EVENT"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change WORK_OF_ART color' data-entity='WORK_OF_ART' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>WORK_OF_ART</span> <span style='color:#475569;'>- Titles of books, songs, etc.</span>", .entity_colors[["WORK_OF_ART"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change LAW color' data-entity='LAW' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>LAW</span> <span style='color:#475569;'>- Named documents made into laws</span>", .entity_colors[["LAW"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change LANGUAGE color' data-entity='LANGUAGE' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>LANGUAGE</span> <span style='color:#475569;'>- Any named language</span>", .entity_colors[["LANGUAGE"]]))
                      ),
                      choiceValues = c("PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE"),
                      selected = c("PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE")
                    )
                  )
                ),
                tags$details(
                  style = "margin-bottom: 6px; background: #f8f9fa; padding: 6px; border-radius: 4px;",
                  tags$summary(style = "cursor: pointer; font-weight: 600; font-size: 16px;", "Numeric & Temporal"),
                  div(
                    style = "padding: 8px 0 0 8px;",
                    checkboxGroupInput("ner_numeric", HTML("<span class='sr-only'>Numeric and temporal entities</span>"), inline = FALSE,
                      choiceNames = list(
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change DATE color' data-entity='DATE' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>DATE</span> <span style='color:#475569;'>- Absolute or relative dates/periods</span>", .entity_colors[["DATE"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change TIME color' data-entity='TIME' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>TIME</span> <span style='color:#475569;'>- Times smaller than a day</span>", .entity_colors[["TIME"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change MONEY color' data-entity='MONEY' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>MONEY</span> <span style='color:#475569;'>- Monetary values including unit</span>", .entity_colors[["MONEY"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change PERCENT color' data-entity='PERCENT' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>PERCENT</span> <span style='color:#475569;'>- Percentage including %%</span>", .entity_colors[["PERCENT"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change QUANTITY color' data-entity='QUANTITY' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>QUANTITY</span> <span style='color:#475569;'>- Measurements (weight, distance)</span>", .entity_colors[["QUANTITY"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change ORDINAL color' data-entity='ORDINAL' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>ORDINAL</span> <span style='color:#475569;'>- first, second, third, etc.</span>", .entity_colors[["ORDINAL"]])),
                        HTML(sprintf("<span class='sidebar-color-picker' role='button' tabindex='0' aria-label='Change CARDINAL color' data-entity='CARDINAL' data-source='spacy' style='display:inline-block;width:12px;height:12px;background:%s;border-radius:2px;margin-right:6px;cursor:pointer;'></span><span style='font-weight:500;'>CARDINAL</span> <span style='color:#475569;'>- Numerals not in other category</span>", .entity_colors[["CARDINAL"]]))
                      ),
                      choiceValues = c("DATE", "TIME", "MONEY", "PERCENT", "QUANTITY", "ORDINAL", "CARDINAL"),
                      selected = c("DATE", "TIME", "MONEY", "PERCENT", "QUANTITY", "ORDINAL", "CARDINAL")
                    )
                  )
                )
              ),
              shinyjs::hidden(
                selectizeInput("spacy_default_entities", HTML("<span class='sr-only'>Default spaCy entities</span>"), choices = NULL)
              )
            ),
            tags$hr(style = "margin: 15px 0; border-color: #dee2e6;"),
            tags$div(
              style = "margin-bottom: 15px;",
              tags$h5(
                HTML("<strong>Domain Entities</strong>"),
                style = "color: #4269BF; margin-bottom: 10px;"
              ),
              selectizeInput(
                "ner_domain_preset",
                "Domain preset",
                choices = c(
                  "None (custom)" = "none",
                  "Special education" = "special_education"
                ),
                selected = "special_education",
                multiple = FALSE,
                options = list(
                  placeholder = "Select a domain"
                )
              ),
              div(
                style = "display: flex; gap: 10px; margin-bottom: 8px;",
                div(
                  style = "flex: 1;",
                  downloadButton("export_domain_preset", "Export",
                    class = "btn-secondary btn-block", icon = icon("download"))
                ),
                div(
                  style = "flex: 1;",
                  actionButton("import_domain_trigger", "Import",
                    class = "btn-secondary btn-block", icon = icon("upload"))
                ),
                tags$input(type = "file", id = "import_domain_preset_file",
                  accept = ".xlsx,.csv", style = "display: none;"),
                tags$script(HTML("
                  $('#import_domain_trigger').on('click', function() {
                    $('#import_domain_preset_file').click();
                  });
                  $('#import_domain_preset_file').on('change', function() {
                    var file = this.files[0];
                    if (file) {
                      var reader = new FileReader();
                      reader.onload = function(e) {
                        Shiny.setInputValue('import_domain_preset_data', {
                          name: file.name,
                          dataurl: e.target.result
                        });
                      };
                      reader.readAsDataURL(file);
                      this.value = '';
                    }
                  });
                "))
              ),
              div(
                uiOutput("domain_entity_categories"),
                uiOutput("custom_entities_ui")
              )
            ),
            tags$hr(style = "margin: 15px 0; border-color: #dee2e6;"),
            tags$div(
              style = "margin-bottom: 15px;",
              tags$h5(
                HTML("<strong>Add Custom Entity</strong>"),
                style = "color: #4269BF; margin-bottom: 10px;"
              ),
              div(
                class = "custom-entity-row",
                style = "display: flex; gap: 8px; align-items: flex-end;",
                div(
                  style = "flex: 0 0 36px;",
                  title = "Select the entity color",
                  if (requireNamespace("colourpicker", quietly = TRUE)) {
                    colourpicker::colourInput("custom_entity_color", HTML("<span class='sr-only'>Custom entity color</span>"),
                      value = "#607D8B", showColour = "background")
                  } else {
                    textInput("custom_entity_color", HTML("<span class='sr-only'>Custom entity color hex</span>"), value = "#607D8B", placeholder = "#HEX")
                  }
                ),
                div(
                  style = "flex: 1;",
                  textInput("custom_entity_name", HTML("<span class='sr-only'>Custom entity name</span>"), placeholder = "Type a new entity")
                ),
                div(
                  style = "flex: 0 0 auto;",
                  actionButton("apply_custom_entity", icon("plus"),
                    class = "btn-primary btn-sm",
                    style = "height: 34px; width: 34px; padding: 0;",
                    title = "Add custom entity", `aria-label` = "Add custom entity")
                )
              ),
              selectizeInput("uncategorized_tokens", HTML("<span class='sr-only'>Uncategorized tokens to assign</span>"),
                choices = NULL, selected = NULL, multiple = TRUE,
                options = list(create = TRUE, placeholder = "Select terms for this entity")
              )
            ),
            tags$hr(style = "margin: 15px 0; border-color: #dee2e6;"),
            div(
              style = "display: flex; gap: 10px; margin-bottom: 15px;",
              div(
                style = "flex: 1;",
                actionButton("apply_ner_filter", "Apply",
                           class = "btn-primary btn-block",
                           icon = icon("play"))
              ),
              div(
                style = "flex: 1;",
                downloadButton("export_entities", "Export",
                           class = "btn-secondary btn-block",
                           icon = icon("download"))
              )
            ),
            shinyjs::hidden(
              selectizeInput("entity_type_filter", HTML("<span class='sr-only'>Entity type filter</span>"), choices = NULL),
              textAreaInput("batch_entity_text", HTML("<span class='sr-only'>Batch entity text input</span>")),
              checkboxInput("batch_include_lemmas", HTML("<span class='sr-only'>Include lemmas in batch</span>"), value = TRUE),
              actionButton("add_custom_entity_type", ""),
              actionButton("tab_type", ""),
              actionButton("tab_upload", ""),
              actionButton("add_batch_entities", ""),
              actionButton("add_batch_entities_bottom", ""),
              actionButton("process_codebook", ""),
              actionButton("process_codebook_bottom", ""),
              fileInput("codebook_upload", HTML("<span class='sr-only'>Upload codebook file</span>"))
            ),
            tags$script(HTML("
              $(document).on('keydown', '.sidebar-color-picker, .entity-delete-btn', function(e) {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  $(this).trigger('click');
                }
              });
              $(document).on('click', '.sidebar-color-picker', function(e) {
                e.stopPropagation();
                e.preventDefault();
                var $el = $(this);
                var entity = $el.data('entity');
                var source = $el.data('source') || '';
                var category = $el.data('category') || '';
                var bgColor = $el.css('background-color');
                var hex = bgColor;
                if (bgColor.indexOf('rgb') === 0) {
                  var parts = bgColor.match(/\\d+/g);
                  if (parts && parts.length >= 3) {
                    hex = '#' +
                      ('0' + parseInt(parts[0]).toString(16)).slice(-2) +
                      ('0' + parseInt(parts[1]).toString(16)).slice(-2) +
                      ('0' + parseInt(parts[2]).toString(16)).slice(-2);
                  }
                }
                Shiny.setInputValue('sidebar_color_edit', {
                  entity: entity,
                  source: source,
                  category: category,
                  color: hex
                }, {priority: 'event'});
              });
            ")),
          tags$script(HTML("
            $(document).on('click', '.entity-visibility-chk', function(e) {
              e.stopPropagation();
              Shiny.setInputValue('entity_visibility_toggle', {
                category: $(this).data('category'),
                source: $(this).data('source'),
                checked: this.checked,
                time: new Date().getTime()
              }, {priority: 'event'});
            });
            $(document).on('click', '.entity-delete-btn', function(e) {
              e.stopPropagation();
              e.preventDefault();
              Shiny.setInputValue('delete_entity_category', {
                category: $(this).data('category'),
                source: $(this).data('source'),
                time: new Date().getTime()
              }, {priority: 'event'});
            });
            "))
          )
        ),
        mainPanel(
          width = 9,
          tabsetPanel(
            id = "conditioned2",
            tabPanel(
              "Annotation",
              value = 1,
              tabsetPanel(
                id = "linguistic_subtabs",
                tabPanel(
                  "Lemmas",
                  value = "lemmas",
                  br(),
                  conditionalPanel(
                    condition = "output.lemma_ready == false",
                    .tab_placeholder(
                      "spell-check",
                      "Click ",
                      .hl("'Apply'"),
                      " to run spaCy, or ",
                      .hl("'Skip'"),
                      " to use standard tokens.",
                      width = 500
                    )
                  ),
                  conditionalPanel(
                    condition = "output.lemma_ready == true",
                    div(
                      style = "margin-bottom: 20px; overflow: visible;",
                      plotly::plotlyOutput("lemma_plot", height = 500, width = "100%")
                    ),
                    br(),
                    DT::dataTableOutput("lemma_table")
                  )
                ),
                tabPanel(
                  "POS Tags",
                  value = "pos",
                  br(),
                  conditionalPanel(
                    condition = "output.pos_ready == false",
                    .tab_placeholder(
                      "tags",
                      "Run Word Forms first, then click ",
                      .hl("'Apply'"),
                      " here.",
                      width = 500
                    )
                  ),
                  conditionalPanel(
                    condition = "output.pos_ready == true",
                    uiOutput("pos_plot_uiOutput"),
                    br(),
                    DT::dataTableOutput("pos_table")
                  )
                ),
                tabPanel(
                  "Morphology",
                  value = "morphology",
                  br(),
                  conditionalPanel(
                    condition = "output.morph_ready == false",
                    .tab_placeholder(
                      "puzzle-piece",
                      "Run Word Forms first, then click ",
                      .hl("'Analyze Morphology'"),
                      ".",
                      width = 500
                    )
                  ),
                  conditionalPanel(
                    condition = "output.morph_ready == true",
                    tabsetPanel(
                      id = "morph_subtabs",
                      tabPanel(
                        "Feature Distribution",
                        br(),
                        uiOutput("morph_warning_ui"),
                        fluidRow(
                          column(6, plotly::plotlyOutput("morph_number_plot", height = "300px")),
                          column(6, plotly::plotlyOutput("morph_tense_plot", height = "300px"))
                        ),
                        fluidRow(
                          column(6, plotly::plotlyOutput("morph_verbform_plot", height = "300px")),
                          column(6, plotly::plotlyOutput("morph_person_plot", height = "300px"))
                        )
                      ),
                      tabPanel(
                        "Additional Features",
                        br(),
                        conditionalPanel(
                          condition = "output.has_additional_features == true && output.has_any_additional_data == true",
                          fluidRow(
                            conditionalPanel(
                              condition = "output.has_case_data == true",
                              column(4, plotly::plotlyOutput("morph_case_plot", height = "300px"))
                            ),
                            conditionalPanel(
                              condition = "output.has_mood_data == true",
                              column(4, plotly::plotlyOutput("morph_mood_plot", height = "300px"))
                            ),
                            conditionalPanel(
                              condition = "output.has_aspect_data == true",
                              column(4, plotly::plotlyOutput("morph_aspect_plot", height = "300px"))
                            )
                          )
                        ),
                        conditionalPanel(
                          condition = "output.has_additional_features == false || output.has_any_additional_data == false",
                          .tab_placeholder(
                            "language",
                            "Select Case, Mood, or Aspect in the sidebar."
                          )
                        )
                      ),
                      tabPanel(
                        "Summary Table",
                        br(),
                        DT::dataTableOutput("morph_summary_table")
                      )
                    )
                  )
                ),
                tabPanel(
                  "Dependencies",
                  value = "dependencies",
                  br(),
                  conditionalPanel(
                    condition = "output.dependencies_ready == false",
                    .tab_placeholder(
                      "sitemap",
                      "Click ",
                      .hl("'Apply'"),
                      " on the Word Forms tab first.",
                      width = 500
                    )
                  ),
                  conditionalPanel(
                    condition = "output.dependencies_ready == true",
                    # Document selector for displaCy visualization
                    div(
                      style = "margin-bottom: 15px;",
                      selectInput(
                        "dep_viz_doc",
                        "Select document to visualize dependencies",
                        choices = NULL,
                        width = "100%"
                      )
                    ),
                    # Download button for Dependency Parsing
                    uiOutput("dep_download_button"),
                    uiOutput("dep_displacy_container"),
                    br(),
                    DT::dataTableOutput("dep_table")
                  )
                ),
                tabPanel(
                  "Entities",
                  value = "ner",
                  br(),
                  conditionalPanel(
                    condition = "output.spacy_ready == false",
                    .tab_placeholder(
                      "id-badge",
                      "Click ",
                      .hl("'Apply'"),
                      " on the Word Forms tab first.",
                      width = 500
                    )
                  ),
                  conditionalPanel(
                    condition = "output.ner_pending == true",
                    .tab_placeholder(
                      "id-badge",
                      "Click ",
                      .hl("'Apply'"),
                      " to extract named entities.",
                      width = 500
                    )
                  ),
                  conditionalPanel(
                    condition = "output.ner_ready == true",
                    # Document selector, displaCy visualization, and download button (conditional)
                    uiOutput("ner_doc_selector"),
                    uiOutput("ner_displacy_container"),
                    uiOutput("ner_download_button"),
                    # Existing frequency plot
                    uiOutput("entity_plot_uiOutput"),
                    br(),
                    uiOutput("entity_table_uiOutput")
                  )
                )
              )
            ),
            tabPanel(
              "Frequency",
              value = 2,
              tags$details(
                class = "qc-options plot-size",
                tags$summary("Plot size"),
                  sliderInput(
                    inputId = "height_frequency_trends",
                    post = " px",
                    label = "Height",
                    min = 200,
                    max = 2000,
                    step = 50,
                    value = 500
                  )
              ),
              conditionalPanel(
                condition = "output.has_frequency_plot == true",
                uiOutput("line_con_var_plot_uiOutput")
              ),
              conditionalPanel(
                condition = "output.has_frequency_plot == false",
                .tab_placeholder(
                  "chart-line",
                  "Select terms, then click ", .hl("'Plot Terms'"), " to plot frequency trends"
                )
              )
            ),
            tabPanel(
              "Keywords",
              value = 3,
              tabsetPanel(
                id = "keywords_subtabs",
                tabPanel(
                  "TF-IDF",
                  value = "tfidf",
                  uiOutput("keywords_tfidf_uiOutput")
                ),
                tabPanel(
                  "Statistical Keyness",
                  value = "keyness",
                  uiOutput("keywords_keyness_uiOutput")
                ),
                tabPanel(
                  "Comparison",
                  value = "comparison",
                  uiOutput("keywords_comparison_uiOutput")
                )
              )
            ),
            tabPanel(
              "Diversity",
              value = 4,
              br(),
              uiOutput("lexical_diversity_uiOutput")
            ),
            tabPanel(
              "Readability",
              value = 5,
              br(),
              uiOutput("readability_results_uiOutput")
            ),
            tabPanel(
              "Log Odds",
              value = 6,
              br(),
              conditionalPanel(
                condition = "output.log_odds_ready == false",
                .tab_placeholder(
                  "balance-scale",
                  "Select a grouping variable and click ",
                  .hl("'Calculate'"),
                  " to compare categories.",
                  width = 500
                )
              ),
              conditionalPanel(
                condition = "output.log_odds_ready == true",
                uiOutput("log_odds_plot_uiOutput"),
                br(),
                DT::dataTableOutput("log_odds_table")
              )
            ),
            tabPanel(
              "Dispersion",
              value = 7,
              br(),
              conditionalPanel(
                condition = "output.dispersion_ready == false",
                .tab_placeholder(
                  "chart-line",
                  "Select terms in the sidebar and click ",
                  .hl("'Analyze'"),
                  " to plot where they appear.",
                  width = 500
                )
              ),
              conditionalPanel(
                condition = "output.dispersion_ready == true",
                uiOutput("dispersion_plot_uiOutput"),
                conditionalPanel(
                  condition = "input.dispersion_show_metrics == true",
                  br(),
                  div(
                    style = "margin-top: 20px;",
                    tags$h5("Dispersion Metrics", style = "color: #4269BF; margin-bottom: 10px;"),
                    DT::dataTableOutput("dispersion_metrics_table")
                  )
                )
              )
            )
          )
        )
      )
}

semantic_analysis_ui_content <- function() {
      sidebarLayout(
        sidebarPanel(
          width = 3,
          class = "sidebar-panel",
          # Categorical variable - only for tabs that use it (Similarity and Comparative)
          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'similarity' || input.semantic_analysis_tabs == 'comparative'",
            div(
              style = "margin-bottom: 15px; padding-bottom: 15px; border-bottom: 1px solid #e2e8f0;",
              selectizeInput(
                "doc_category_var",
                "Categorical variable",
                choices = NULL,
                selected = "",
                options = list(
                  allowEmptyOption = TRUE,
                  persist = TRUE,
                  placeholder = "Optional"
                )
              )
            )
          ),
          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'summary'",
            tags$h5(strong("Configure document metadata"), style = "color: #4269BF; margin-bottom: 10px;"),
            div(class = "checkbox-margin",
              selectizeInput(
                "doc_id_var",
                "Document ID variable",
                choices = NULL,
                selected = "",
                options = list(
                  allowEmptyOption = TRUE,
                  persist = TRUE,
                  placeholder = "Optional"
                )
              )
            ),
            br(),
            div(
              style = "margin-bottom: 15px;",
              actionButton("process_documents", "Process", class = "btn-primary btn-block")
            )
          ),
          conditionalPanel(
            condition = "input.semantic_analysis_tabs != 'summary' && input.semantic_analysis_tabs != 'sentiment'",
            div(
              style = "margin-bottom: 8px;",
              uiOutput("semantic_feature_space_selector")
            )
          ),

          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'similarity'",
            tags$h5(HTML("<strong>Document Similarity</strong> <a href='https://www.sbert.net/' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin-bottom: 10px;"),

            conditionalPanel(
              condition = "input.semantic_feature_space == 'embeddings'",
              tags$label("Embedding Configuration", style = "font-weight: 600; margin-bottom: 8px; display: block; color: #4269BF;"),
              tags$p(class = "qc-tip", "Compares documents by meaning."),
              uiOutput("embedding_status_ui"),
              tags$details(
                class = "ai-provider",
                tags$summary("AI provider", tags$span(class = "ai-provider-name")),
                radioButtons(
                  "embedding_provider",
                  "AI provider",
                  choices = .embed_provider_choices,
                  selected = .embed_provider_default,
                  inline = FALSE
                ),
                conditionalPanel(
                  condition = "input.embedding_provider == 'sentence-transformers'",
                  selectizeInput(
                    "embedding_st_model",
                    "Model",
                    choices = c(
                      "all-MiniLM-L6-v2 (fast)" = "all-MiniLM-L6-v2",
                      "all-mpnet-base-v2 (higher quality)" = "all-mpnet-base-v2",
                      "BGE Small EN v1.5 (fast, strong retrieval)" = "BAAI/bge-small-en-v1.5",
                      "BGE Base EN v1.5 (BERTopic-optimized)" = "BAAI/bge-base-en-v1.5",
                      "E5 Base v2 (instructor-tuned)" = "intfloat/e5-base-v2",
                      "Nomic Embed Text v2 (multilingual)" = "nomic-ai/nomic-embed-text-v2-moe",
                      "GTE Multilingual Base (fast, multilingual)" = "Alibaba-NLP/gte-multilingual-base"
                    ),
                    selected = NULL,
                    options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                  ),
                  tags$p(
                    class = "qc-tip",
                    "Requires Python and sentence-transformers."
                  )
                ),
                conditionalPanel(
                  condition = "input.embedding_provider == 'openai'",
                  selectizeInput(
                    "embedding_openai_model",
                    "OpenAI model",
                    choices = c("Text Embedding 3 Small (default)" = "text-embedding-3-small", "Text Embedding 3 Large (higher quality)" = "text-embedding-3-large"),
                    selected = NULL,
                    options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                  ),
                  .password_input("embedding_openai_api_key", "API key", placeholder = "sk-..."),
                  conditionalPanel(
                    condition = "output.has_openai_key",
                    tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                      icon("check-circle"), " Key stored. Enter new key to override.")
                  )
                ),
                conditionalPanel(
                  condition = "input.embedding_provider == 'gemini'",
                  selectizeInput(
                    "embedding_gemini_model",
                    "Gemini model",
                    choices = c("Gemini Embedding 001" = "gemini-embedding-001", "Gemini Embedding 2 Preview" = "gemini-embedding-2-preview"),
                    selected = NULL,
                    options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                  ),
                  .password_input("embedding_gemini_api_key", "API key", placeholder = "AIza..."),
                  conditionalPanel(
                    condition = "output.has_gemini_key",
                    tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                      icon("check-circle"), " Key stored. Enter new key to override.")
                  )
                )
              ),
              div(
                style = "margin-bottom: 15px;",
                actionButton("generate_embeddings", "Generate Embeddings", class = "btn-primary btn-block")
              ),
              tags$hr(style = "margin: 10px 0; border-color: #dee2e6;")
            ),
            conditionalPanel(
              condition = "input.semantic_feature_space == 'words'"
            ),
            conditionalPanel(
              condition = "input.semantic_feature_space == 'ngrams'"
            ),
            div(
              style = "margin-bottom: 15px;",
              actionButton("calculate_similarity", "Calculate", class = "btn-primary btn-block")
            ),
            div(
              style = "margin-bottom: 8px;",
              selectizeInput(
                "heatmap_category_filter",
                "Filter by category",
                choices = c("All categories" = "all"),
                selected = "all"
              )
            ),
            tags$div(
              id = "words_similarity_ready_status",
              class = "status-sidebar-success",
              style = "display: none;",
              tags$i(class = "fa fa-check-circle status-icon status-icon-success"),
              tags$span("Words similarity ready.")
            ),
            tags$div(
              id = "ngrams_similarity_ready_status",
              class = "status-sidebar-success",
              style = "display: none;",
              tags$i(class = "fa fa-check-circle status-icon status-icon-success"),
              tags$span("N-grams similarity ready.")
            ),
            tags$div(
              id = "topics_similarity_ready_status",
              class = "status-sidebar-success",
              style = "display: none;",
              tags$i(class = "fa fa-check-circle status-icon status-icon-success"),
              tags$span("Topics similarity ready.")
            ),
            tags$div(
              id = "embeddings_similarity_ready_status",
              class = "status-sidebar-success",
              style = "display: none;",
              tags$i(class = "fa fa-check-circle status-icon status-icon-success"),
              tags$span("Embeddings similarity ready.")
            ),
            actionButton("visualize_similarity", "Visualize", class = "btn-primary btn-block", icon = icon("chart-bar"))
          ),

          # Comparative Analysis Controls (new subtab)
          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'comparative'",
            tags$label(HTML("<strong>Comparative Analysis</strong>"), style = "font-weight: 700; margin-bottom: 8px; display: block;"),
            tags$div(
              class = "status-main-info",
              "Compare one category with the others."
            ),
            uiOutput("gap_reference_category_ui"),
            sliderInput(
              "gap_unique_threshold",
              "Unique threshold",
              min = 0.3, max = 0.9, value = 0.6, step = 0.05
            ),
            sliderInput(
              "gap_cross_policy_max",
              "Cross-category max",
              min = 0.6, max = 1.0, value = 0.8, step = 0.05
            ),
            actionButton("run_gap_analysis", "Compare", class = "btn-info btn-block", icon = icon("search-minus")),
            tags$div(
              id = "gap_analysis_ready_status",
              class = "status-sidebar-success",
              style = "display: none; margin-top: 10px;",
              tags$i(class = "fa fa-check-circle status-icon status-icon-success"),
              tags$span("Comparative analysis done.")
            )
          ),

          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'search'",
            tags$p(class = "qc-tip", "Finds documents that match a query."),
            selectInput(
              "search_method",
              "Search method",
              choices = c(
                "Keyword" = "keyword",
                "Words" = "words",
                "N-grams" = "ngrams",
                "Embeddings" = "embeddings",
                "RAG Q&A (LLM)" = "rag"
              ),
              selected = "keyword"
            ),
            conditionalPanel(
              condition = "input.search_method != 'keyword' && input.search_method != 'rag' && input.search_method != 'embeddings'",
              uiOutput("search_method_status_message")
            ),
            conditionalPanel(
              condition = "input.search_method == 'embeddings'",
              tags$details(
                class = "ai-provider",
                tags$summary("AI provider", tags$span(class = "ai-provider-name")),
                radioButtons(
                  "search_embedding_provider",
                  "AI provider",
                  choices = .embed_provider_choices,
                  selected = .embed_provider_default
                ),
                conditionalPanel(
                  condition = "input.search_embedding_provider == 'sentence-transformers'",
                  selectizeInput(
                    "search_embedding_st_model",
                    "Model",
                    choices = c(
                      "all-MiniLM-L6-v2 (fast)" = "all-MiniLM-L6-v2",
                      "all-mpnet-base-v2 (higher quality)" = "all-mpnet-base-v2",
                      "BGE Small EN v1.5 (fast, strong retrieval)" = "BAAI/bge-small-en-v1.5",
                      "BGE Base EN v1.5 (BERTopic-optimized)" = "BAAI/bge-base-en-v1.5",
                      "E5 Base v2 (instructor-tuned)" = "intfloat/e5-base-v2",
                      "Nomic Embed Text v2 (multilingual)" = "nomic-ai/nomic-embed-text-v2-moe",
                      "GTE Multilingual Base (fast, multilingual)" = "Alibaba-NLP/gte-multilingual-base"
                    ),
                    selected = NULL,
                    options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                  ),
                  tags$p(
                    class = "qc-tip",
                    "Requires Python and sentence-transformers."
                  )
                ),
                conditionalPanel(
                  condition = "input.search_embedding_provider == 'openai'",
                  selectizeInput(
                    "search_embedding_openai_model",
                    "OpenAI model",
                    choices = c(
                      "Text Embedding 3 Small (default)" = "text-embedding-3-small",
                      "Text Embedding 3 Large (higher quality)" = "text-embedding-3-large"
                    ),
                    selected = NULL,
                    options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                  ),
                  .password_input("search_embedding_openai_api_key", "API key", placeholder = "sk-..."),
                  conditionalPanel(
                    condition = "output.has_openai_key",
                    tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                      icon("check-circle"), " Key stored. Enter new key to override.")
                  )
                ),
                conditionalPanel(
                  condition = "input.search_embedding_provider == 'gemini'",
                  selectizeInput(
                    "search_embedding_gemini_model",
                    "Gemini model",
                    choices = c("Gemini Embedding 001" = "gemini-embedding-001", "Gemini Embedding 2 Preview" = "gemini-embedding-2-preview"),
                    selected = NULL,
                    options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                  ),
                  .password_input("search_embedding_gemini_api_key", "API key", placeholder = "AIza..."),
                  conditionalPanel(
                    condition = "output.has_gemini_key",
                    tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                      icon("check-circle"), " Key stored. Enter new key to override.")
                  )
                )
              )
            ),
            conditionalPanel(
              condition = "input.search_method == 'rag'",
              tags$details(
                class = "ai-provider",
                tags$summary("AI provider", tags$span(class = "ai-provider-name")),
                radioButtons(
                  "rag_provider",
                  "AI provider",
                  choices = .llm_provider_choices_local,
                  selected = .llm_provider_default
                ),
                conditionalPanel(
                  condition = "input.rag_provider == 'openai'",
                  selectizeInput(
                    "rag_openai_model",
                    "OpenAI model",
                    choices = c("GPT-6 Luna" = "gpt-6-luna"),
                    selected = NULL,
                    options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                  ),
                  .password_input("rag_openai_api_key", "API key", placeholder = "sk-..."),
                  conditionalPanel(
                    condition = "output.has_openai_key",
                    tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                      icon("check-circle"), " Key stored. Enter new key to override.")
                  )
                ),
                conditionalPanel(
                  condition = "input.rag_provider == 'gemini'",
                  selectizeInput(
                    "rag_gemini_model",
                    "Gemini model",
                    choices = c("Gemini 3.5 Flash Lite (default, economy)" = "gemini-3.5-flash-lite", "Gemini 3.8 Flash" = "gemini-3.8-flash"),
                    selected = NULL,
                    options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                  ),
                  .password_input("rag_gemini_api_key", "API key", placeholder = "AIza..."),
                  conditionalPanel(
                    condition = "output.has_gemini_key",
                    tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                      icon("check-circle"), " Key stored. Enter new key to override.")
                  )
                )
              )
            ),
            div(
              uiOutput("search_query_input"),
              sliderInput(
                "semantic_search_top_k",
                "Results to return",
                value = 5,
                min = 1,
                max = 20,
                step = 1
              ),
              br(),
              div(
                style = "margin-bottom: 15px;",
                actionButton("run_semantic_search", "Search", class = "btn-primary btn-block", icon = icon("search"))
              )
            )
          ),
          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'clustering'",
            tags$div(
              style = "display: flex; align-items: center; justify-content: space-between; margin-bottom: 15px;",
              tags$h5(HTML("<strong>Find Document Groups</strong> <a href='https://scikit-learn.org/stable/modules/clustering.html' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin: 0;"),
              actionLink("showClusteringInfo", icon("info-circle"),
                        style = "color: #4269BF; font-size: 16px;",
                        title = "Grouping guide")
            ),


            div(
              radioButtons(
                "clustering_approach",
                "Number of groups",
                choices = list(
                  "Find automatically" = "auto",
                  "Set it myself" = "manual",
                  "Choose an algorithm" = "method"
                ),
                selected = "auto"
              ),

              conditionalPanel(
                condition = "input.clustering_approach == 'manual'",
                numericInput(
                  "manual_n_clusters",
                  "Groups",
                  value = 4,
                  min = 2,
                  max = 15
                )
              ),

              conditionalPanel(
                condition = "input.clustering_approach == 'method'",
                selectInput(
                  "semantic_cluster_method",
                  "Algorithm",
                  choices = c(
                    "K-means" = "kmeans",
                    "Hierarchical" = "hierarchical",
                    "DBSCAN (density-based)" = "dbscan"
                  ),
                  selected = "kmeans"
                ),
                tags$p(
                  "For keyword themes, use Topic Modeling.",
                  style = "font-size: 16px; color: #6b7280; margin-top: 5px;"
                ),
                conditionalPanel(
                  condition = "input.semantic_cluster_method == 'kmeans'",
                  numericInput(
                    "kmeans_n_clusters",
                    "Groups (0 = automatic)",
                    value = 0,
                    min = 0,
                    max = 20,
                    step = 1
                  )
                )
              )
            ),

            tags$details(
              class = "qc-options",
              tags$summary("More settings"),
              div(
                style = "margin-top: 10px; padding: 10px; border-radius: 4px;",
                sliderInput(
                  "semantic_cluster_seed",
                  "Random seed",
                  value = 123,
                  min = 1,
                  max = 1000,
                  step = 1
                ),
                selectInput(
                  "semantic_cluster_table_view",
                  "Table view",
                  choices = c(
                    "Cluster summary" = "summary",
                    "Document details" = "details"
                  ),
                  selected = "summary"
                )
              )
            ),

            div(
              style = "margin-bottom: 15px;",
              actionButton(
                "run_semantic_analysis_clustering",
                "Discover",
                class = "btn-primary btn-block",
                icon = icon("magnifying-glass-chart")
              )
            )
          ),
            conditionalPanel(
              condition = "output.has_clustering_results && input.semantic_analysis_tabs == 'clustering'",
            div(
              style = "margin-top: 15px;",
            tags$h5(strong("Group Labels"), style = "color: #4269BF; margin-bottom: 15px;"),
            uiOutput("cluster_labeling_status"),

            tags$details(
              class = "ai-provider",
              tags$summary("AI provider", tags$span(class = "ai-provider-name")),
              radioButtons(
                "cluster_label_provider",
                "AI provider",
                choices = .llm_provider_choices_local,
                selected = .llm_provider_default,
                inline = FALSE
              ),
  
              conditionalPanel(
                condition = "input.cluster_label_provider == 'openai'",
                selectizeInput(
                  "cluster_openai_model",
                  "OpenAI model",
                  choices = c("GPT-6 Luna" = "gpt-6-luna"),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("cluster_openai_api_key", "API key", placeholder = "sk-..."),
                conditionalPanel(
                  condition = "output.has_openai_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              ),
  
              conditionalPanel(
                condition = "input.cluster_label_provider == 'gemini'",
                selectizeInput(
                  "cluster_gemini_model",
                  "Gemini model",
                  choices = c("Gemini 3.5 Flash Lite (default, economy)" = "gemini-3.5-flash-lite", "Gemini 3.8 Flash" = "gemini-3.8-flash"),
                  selected = NULL,
                  options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
                ),
                .password_input("cluster_gemini_api_key", "API key", placeholder = "AIza..."),
                conditionalPanel(
                  condition = "output.has_gemini_key",
                  tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                    icon("check-circle"), " Key stored. Enter new key to override.")
                )
              )
            ),

            numericInput(
              "top_terms_for_labels",
              "Top terms per group",
              value = 10,
              min = 5,
              max = 20,
              step = 1
            ),

            actionButton(
              "generate_cluster_labels",
              "Generate Labels",
              class = "btn-primary btn-block",
              icon = .ai_mark()
            )
            )
          ),
          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'sentiment'",
            tags$h5(HTML("<strong>Sentiment & Emotion Analysis</strong> <a href='https://github.com/juliasilge/tidytext' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin-bottom: 10px;"),

            uiOutput("sentiment_status_message"),
            conditionalPanel(
              condition = "input.semantic_analysis_tabs == 'sentiment'",
              radioButtons(
                "sentiment_method",
                tags$span("Analysis method", title = "Each method is domain-specific. Check it fits the text and spot-check results."),
                choices = c(
                  "Lexicon (fast)" = "lexicon",
                  "Classifier (accurate)" = "neural",
                  "LLM (explains)" = "llm"
                ),
                selected = "lexicon",
                inline = FALSE
              ),
              conditionalPanel(
                condition = "input.sentiment_method == 'lexicon'",
                selectInput(
                  "sentiment_lexicon",
                  "Sentiment lexicon",
                  choices = sentiment_lexicons,
                  selected = "sentimentr"
                ),
                tags$details(
                  class = "qc-options",
                  tags$summary("Options"),
                checkboxInput(
                  "sentiment_domain_neutral",
                  "Score subject terms as neutral",
                  value = TRUE
                ),
                conditionalPanel(
                  condition = "input.sentiment_lexicon == 'sentimentr'",
                  tags$p(
                    class = "qc-tip",
                    style = "margin-top: -8px;",
                    HTML("Adjusts for negators and amplifiers. <a href='https://github.com/trinker/sentimentr' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;'>Source</a>")
                  )
                ),
                sliderInput("sentiment_top_words", "Words behind the scores",
                            min = 5, max = 40, value = 20, step = 5)
                ),
                actionButton("run_sentiment_analysis", "Analyze Sentiment", class = "btn-primary btn-block")
              ),
              conditionalPanel(
                condition = "input.sentiment_method == 'neural'",
                selectInput(
                  "neural_sentiment_model",
                  "Sentiment model",
                  choices = c(
                    "DistilBERT SST-2 (fast)" = "distilbert-base-uncased-finetuned-sst-2-english",
                    "RoBERTa Sentiment (accurate)" = "cardiffnlp/twitter-roberta-base-sentiment-latest",
                    "BERT Multilingual" = "nlptown/bert-base-multilingual-uncased-sentiment"
                  ),
                  selected = "distilbert-base-uncased-finetuned-sst-2-english"
                ),
                actionButton("run_neural_sentiment", "Analyze Sentiment", class = "btn-primary btn-block")
              ),
              conditionalPanel(
                condition = "input.sentiment_method == 'llm'",
                tags$details(
                  class = "ai-provider",
                  tags$summary("AI provider", tags$span(class = "ai-provider-name")),
                  radioButtons(
                    "llm_sentiment_provider",
                    "AI provider",
                    choices = .llm_provider_choices_local,
                    selected = .llm_provider_default,
                    inline = FALSE
                  ),
                  uiOutput("llm_sentiment_model_ui")
                ),
                tags$details(
                  class = "qc-options",
                  tags$summary("Options"),
                checkboxInput(
                  "llm_sentiment_explanation",
                  "Include sentiment explanations",
                  value = TRUE
                ),
                numericInput(
                  "llm_sentiment_batch_size",
                  "Batch size",
                  value = 5,
                  min = 1,
                  max = 20,
                  step = 1
                )
                ),
                actionButton("run_llm_sentiment", "Analyze Sentiment", class = "btn-primary btn-block", icon = .ai_mark())
              )
            ),
            conditionalPanel(
              condition = "input.sentiment_subtabs == 'category'",
              selectizeInput(
                "sentiment_category_var",
                "Categorical variable",
                choices = NULL,
                multiple = FALSE
              ),
              selectInput(
                "category_plot_type",
                "Plot type",
                choices = c(
                  "Bar chart" = "bar",
                  "Box plot" = "box",
                  "Violin plot" = "violin"
                ),
                selected = "bar"
              )
            ),
            conditionalPanel(
              condition = "input.sentiment_subtabs == 'document'",
              selectizeInput(
                "sentiment_doc_id_var",
                "Document ID variable",
                choices = NULL,
                selected = "",
                options = list(
                  allowEmptyOption = TRUE,
                  persist = TRUE,
                  placeholder = "Optional"
                )
              ),
              sliderInput(
                "sentiment_top_docs",
                "Documents to show",
                value = 10,
                min = 1,
                max = 50,
                step = 1
              )
            ),
            conditionalPanel(
              condition = "input.sentiment_subtabs == 'emotion'",
              uiOutput("emotion_ready_indicator"),
              uiOutput("emotion_warning_message"),
              checkboxInput(
                "normalize_emotions",
                "Normalize emotion scores",
                value = FALSE
              ),
              selectizeInput(
                "emotion_group_var",
                "Group by variable",
                choices = NULL,
                multiple = FALSE,
                options = list(placeholder = "Optional")
              )
            )
          ),
          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'wordcloud'",
            tags$h5(HTML("<strong>Word Cloud</strong> <a href='https://lepennec.github.io/ggwordcloud/' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin-bottom: 10px;"),
            selectizeInput(
              "wordcloud_group_var",
              "Compare by",
              choices = c("None" = "None"),
              selected = "None"
            ),
            selectInput(
              "wordcloud_metric",
              "Size words by",
              choices = c("Term frequency" = "frequency",
                          "Document frequency" = "docfreq"),
              selected = "frequency"
            ),
            sliderInput(
              "wordcloud_max_words",
              "Words to show",
              value = 100, min = 10, max = 300, step = 10
            ),
            numericInput(
              "wordcloud_min_freq",
              "Minimum frequency",
              value = 1, min = 1, step = 1
            ),
            tags$details(
              class = "qc-options",
              tags$summary("Display options"),
              if (requireNamespace("colourpicker", quietly = TRUE)) {
                colourpicker::colourInput("wordcloud_color", "Color scale", value = "#4269BF")
              } else {
                textInput("wordcloud_color", "Color scale", value = "#4269BF")
              },
              selectInput(
                "wordcloud_shape",
                "Shape",
                choices = c("Circle" = "circle", "Cardioid" = "cardioid",
                            "Diamond" = "diamond", "Square" = "square",
                            "Triangle" = "triangle-upright",
                            "Triangle (rotated)" = "triangle-forward",
                            "Pentagon" = "pentagon", "Star" = "star"),
                selected = "circle"
              ),
              sliderInput(
                "wordcloud_rotate",
                "Words rotated",
                value = 0, min = 0, max = 0.5, step = 0.05
              ),
              sliderInput(
                "wordcloud_max_size",
                "Largest word size",
                value = 26, min = 8, max = 60, step = 2
              ),
              checkboxInput(
                "wordcloud_area",
                "Scale by area, not height",
                value = FALSE
              )
            ),
            actionButton("run_wordcloud", "Generate", class = "btn-primary btn-block",
                         icon = icon("cloud"))
          ),
          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'cooccurrence'",
            tags$h5(HTML("<strong>Word Co-occurrence Networks</strong> <a href='https://igraph.org/r/' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin-bottom: 10px;"),
            uiOutput("cooccur_feature_status"),
            selectizeInput(
              "doc_var_co_occurrence",
              "Categorical variable",
              choices = NULL,
              multiple = FALSE,
              options = list(placeholder = "Optional")
            ),
            div(
              id = "global_cooccur_params", class = "global-params",
              radioButtons(
                "cooccur_edge_metric",
                "Edge weight",
                choices = c("Co-occurrence count" = "count", "PMI (downweights common words)" = "pmi"),
                selected = "count"
              ),
              sliderInput(
                "co_occurence_number_global",
                "Minimum co-occurrences",
                value = 10,
                min = 2,
                max = 150,
                step = 1
              ),
              sliderInput(
                "top_node_n_co_occurrence_global",
                "Top N nodes",
                value = 20,
                min = 2,
                max = 150,
                step = 1
              ),
              tags$details(
                class = "qc-options",
                tags$summary("Display options"),
                sliderInput(
                  "node_label_size_cooccur",
                  "Node label size (0 hides labels)",
                  value = 22,
                  min = 0,
                  max = 40,
                  step = 2
                ),
                selectInput(
                  "community_method_cooccur",
                  "Community detection",
                  choices = c("Leiden (recommended)" = "leiden",
                              "Louvain" = "louvain"),
                  selected = "leiden"
                ),
                selectInput(
                  "node_size_cooccur",
                  "Node size by",
                  choices = c(
                    "Degree (connections)" = "degree",
                    "Betweenness (bridging)" = "betweenness",
                    "Frequency (word count)" = "frequency"
                  ),
                  selected = "degree"
                ),
                if (requireNamespace("colourpicker", quietly = TRUE)) {
                  colourpicker::colourInput("edge_color_cooccur", "Edge color", value = "#5C5CFF")
                } else {
                  textInput("edge_color_cooccur", "Edge color", value = "#5C5CFF")
                },
                selectInput(
                  "node_color_cooccur",
                  "Node color by",
                  choices = c(
                    "Community" = "community",
                    "Frequency (word count)" = "frequency"
                  ),
                  selected = "community"
                ),
                sliderInput(
                  "nrows_co_occurrence",
                  "Row numbers",
                  value = 1,
                  min = 1,
                  max = 10,
                  step = 1
                ),
                numericInput(
                  "seed_cooccur",
                  "Layout seed",
                  value = 2026, min = 1, max = 999999, step = 1
                )
              ),
                div(style = "font-size: 16px;",
                    checkboxInput("showlegend_cooccur", "Show legend", value = TRUE)),
              div(
                class = "category-toggle",
                div(style = "font-size: 16px;", checkboxInput("use_category_cooccur",
                  "Use category-specific analysis",
                  value = FALSE
                ))
              )
            ),
            conditionalPanel(
              condition = "input.use_category_cooccur == true && input.doc_var_co_occurrence != 'None' && input.doc_var_co_occurrence != ''",
              tags$div(
                class = "status-main-warning",
                "Uses the largest categories."
              ),
              uiOutput("top_n_selector_cooccur"),
              uiOutput("category_selector_cooccur"),
              uiOutput("category_cooccur_controls")
            ),
            actionButton("plot_word_co_occurrence_network", "Plot Network", class = "btn-primary btn-block"),
            conditionalPanel(
              condition = "output.has_cooccurrence_plot == true",
              tags$div(
                style = "margin-top: 8px; display: flex; gap: 6px;",
                downloadButton("download_cooccur_html", "HTML",
                               class = "btn-default btn-block",
                               style = "margin: 0; flex: 1;")
              )
            )
          ),
          conditionalPanel(
            condition = "input.semantic_analysis_tabs == 'correlation'",
            tags$h5(HTML("<strong>Word Correlation Networks</strong> <a href='https://igraph.org/r/' target='_blank' rel='noopener noreferrer' onclick='window.open(this.href); return false;' style='font-size: 16px;'>Source</a>"), style = "color: #4269BF; margin-bottom: 10px;"),
            selectizeInput(
              "doc_var_correlation",
              "Categorical variable",
              choices = NULL,
              multiple = FALSE,
              options = list(placeholder = "Optional")
            ),
            div(
              id = "global_corr_params", class = "global-params",
              sliderInput(
                "common_term_n_global",
                "Common terms",
                value = 20,
                min = 5,
                max = 150,
                step = 1
              ),
              sliderInput(
                "corr_n_global",
                "Minimum correlation",
                value = 0.4,
                min = 0,
                max = 1,
                step = 0.1
              ),
              sliderInput(
                "top_node_n_correlation_global",
                "Top N nodes",
                value = 20,
                min = 2,
                max = 150,
                step = 1
              ),
              tags$details(
                class = "qc-options",
                tags$summary("Display options"),
                sliderInput(
                  "node_label_size_corr",
                  "Node label size (0 hides labels)",
                  value = 22,
                  min = 0,
                  max = 40,
                  step = 2
                ),
                selectInput(
                  "community_method_corr",
                  "Community detection",
                  choices = c("Leiden (recommended)" = "leiden",
                              "Louvain" = "louvain"),
                  selected = "leiden"
                ),
                selectInput(
                  "node_size_corr",
                  "Node size by",
                  choices = c(
                    "Degree (connections)" = "degree",
                    "Betweenness (bridging)" = "betweenness",
                    "Frequency (word count)" = "frequency"
                  ),
                  selected = "degree"
                ),
                if (requireNamespace("colourpicker", quietly = TRUE)) {
                  colourpicker::colourInput("edge_color_corr", "Edge color", value = "#5C5CFF")
                } else {
                  textInput("edge_color_corr", "Edge color", value = "#5C5CFF")
                },
                selectInput(
                  "node_color_corr",
                  "Node color by",
                  choices = c(
                    "Community" = "community",
                    "Frequency (word count)" = "frequency"
                  ),
                  selected = "community"
                ),
                sliderInput(
                  "nrows_correlation",
                  "Row numbers",
                  value = 1,
                  min = 1,
                  max = 10,
                  step = 1
                ),
                numericInput(
                  "seed_corr",
                  "Layout seed",
                  value = 2026, min = 1, max = 999999, step = 1
                )
              ),
                div(style = "font-size: 16px;",
                    checkboxInput("showlegend_corr", "Show legend", value = TRUE)),
              div(
                class = "category-toggle",
                div(style = "font-size: 16px;", checkboxInput("use_category_corr",
                  "Use category-specific analysis",
                  value = FALSE
                ))
              )
            ),
            conditionalPanel(
              condition = "input.use_category_corr == true && input.doc_var_correlation != 'None' && input.doc_var_correlation != ''",
              tags$div(
                class = "status-main-warning",
                tags$i(class = "fa fa-exclamation-triangle status-icon status-icon-warning"),
                "Uses the largest categories."
              ),
              uiOutput("top_n_selector_corr"),
              uiOutput("category_selector_corr"),
              uiOutput("category_corr_controls")
            ),
            actionButton("plot_word_correlation_network", "Plot Network", class = "btn-primary btn-block"),
            conditionalPanel(
              condition = "output.has_correlation_plot == true",
              tags$div(
                style = "margin-top: 8px; display: flex; gap: 6px;",
                downloadButton("download_corr_html", "HTML",
                               class = "btn-default btn-block",
                               style = "margin: 0; flex: 1;")
              )
            )
          )
        ),
        mainPanel(
          width = 9,
          tabsetPanel(
            id = "semantic_analysis_tabs",
            tabPanel(
              "Setup",
              value = "summary",
              br(),
              conditionalPanel(
                condition = "output.has_documents == true",
                DT::dataTableOutput("document_summary_table")
              ),
              conditionalPanel(
                condition = "output.has_documents == false",
                .tab_placeholder(
                  "upload",
                  "Load data in the ",
                  .hl("Upload"),
                  " tab, then click ",
                  .hl("'Process'"),
                  " in the sidebar"
                )
              )
            ),
            tabPanel(
              "Word Cloud",
              value = "wordcloud",
              conditionalPanel(
                condition = "output.has_dfm_results == false",
                .tab_placeholder("cloud", "Create a document-feature matrix in the ", .hl("Preprocess"), " tab first")
              ),
              conditionalPanel(
                condition = "output.has_dfm_results == true",
                tabsetPanel(
                  id = "wordcloud_subTab",
                  tabPanel(
                    "Plot",
                    br(),
                    shiny::plotOutput("semantic_wordcloud", height = "620px")
                  ),
                  tabPanel(
                    "Table",
                    br(),
                    DT::dataTableOutput("semantic_wordcloud_table")
                  )
                )
              )
            ),
            tabPanel(
              "Co-occurrence",
              value = "cooccurrence",
              tags$style(
                HTML(
                  ".plot-container {
                                max-height: 4000px;
                                max-width: 3000px;
                                overflow: auto; }"
                )
              ),
              tabsetPanel(
                id = "word_co_occur_subTab",
                tabPanel(
                  "Plot",
                  tags$details(
                    class = "qc-options plot-size",
                    tags$summary("Plot size"),
                      div(
                        style = "display:inline-block",
                        sliderInput(
                          inputId = "height_word_co_occurrence_network_plot",
                          post = " px",
                          label = "Height",
                          min = 200,
                          max = 4000,
                          step = 5,
                          value = 700
                        )
                      ),
                      div(
                        style = "display:inline-block",
                        sliderInput(
                          inputId = "width_word_co_occurrence_network_plot",
                          post = " px",
                          label = "Width",
                          min = 500,
                          max = 3000,
                          step = 5,
                          value = 1000
                        )
                      )
                  ),
                  uiOutput("word_co_occurrence_network_plot_uiOutput")
                ),
                tabPanel(
                  "Table",
                  uiOutput("word_co_occurrence_network_table_uiOutput")
                ),
                tabPanel(
                  "Summary",
                  uiOutput("word_co_occurrence_network_summary_uiOutput")
                )
              )
            ),
            tabPanel(
              "Correlation",
              value = "correlation",
              tags$style(
                HTML(
                  ".plot-container {
                                max-height: 4000px;
                                max-width: 3000px;
                                overflow: auto; }"
                )
              ),
              tabsetPanel(
                id = "word_correlation_subTab",
                tabPanel(
                  "Plot",
                  tags$details(
                    class = "qc-options plot-size",
                    tags$summary("Plot size"),
                      div(
                        style = "display:inline-block",
                        sliderInput(
                          inputId = "height_word_correlation_network_plot",
                          post = " px",
                          label = "Height",
                          min = 200,
                          max = 4000,
                          step = 5,
                          value = 700
                        )
                      ),
                      div(
                        style = "display:inline-block",
                        sliderInput(
                          inputId = "width_word_correlation_network_plot",
                          post = " px",
                          label = "Width",
                          min = 500,
                          max = 3000,
                          step = 5,
                          value = 1000
                        )
                      )
                  ),
                  uiOutput("word_correlation_network_plot_uiOutput")
                ),
                tabPanel(
                  "Table",
                  uiOutput("word_correlation_network_table_uiOutput")
                ),
                tabPanel(
                  "Summary",
                  uiOutput("word_correlation_network_summary_uiOutput")
                )
              )
            ),
            tabPanel(
              "Similarity",
              value = "similarity",
              conditionalPanel(
                condition = "output.has_documents == false",
                .tab_placeholder("cog", "Process documents in the ", .hl("Setup"), " tab first")
              ),
              conditionalPanel(
                condition = "output.has_documents == true && output.has_similarity_calculation == false",
                .tab_placeholder(
                  "calculator",
                  "Click ",
                  .hl("'Calculate'"),
                  " to see results"
                )
              ),
              conditionalPanel(
                condition = "output.has_documents == true && output.has_similarity_calculation == true && output.has_similarity_analysis == false",
                verbatimTextOutput("similarity_calculation_summary")
              ),
              conditionalPanel(
                condition = "output.has_documents == true && output.has_similarity_analysis == true",
                plotly::plotlyOutput("semantic_similarity_plot",
                  height = "auto", width = "100%"
                ),
                br(),
                DT::dataTableOutput("semantic_similarity_stats")
              )
            ),
            tabPanel(
              "Comparative",
              value = "comparative",
              br(),
              conditionalPanel(
                condition = "output.has_documents == false",
                .tab_placeholder("balance-scale", "Process documents in the Setup tab first", width = 500)
              ),
              conditionalPanel(
                condition = "output.has_documents == true && output.has_gap_analysis == false",
                .tab_placeholder(
                  "balance-scale",
                  "Click Compare to find what is unique to each category.",
                  width = 500
                )
              ),
              conditionalPanel(
                condition = "output.has_documents == true && output.has_gap_analysis == true",
                tags$h5(HTML("<strong>Comparative Analysis Results</strong>"), style = "color: #4269BF; margin-bottom: 15px;"),
                uiOutput("gap_reference_category_label"),
                tabsetPanel(
                  id = "gap_analysis_tabs",
                  tabPanel(
                    "Summary",
                    icon = icon("clipboard-list"),
                    br(),
                    DT::dataTableOutput("gap_summary_stats")
                  ),
                  tabPanel(
                    "Heatmap",
                    icon = icon("grip"),
                    br(),
                    tags$p("Reference documents against the other categories.",
                           style = "color: #475569; font-size: 16px; margin-bottom: 10px;"),
                    plotly::plotlyOutput("gap_cross_category_heatmap", height = "600px")
                  ),
                  tabPanel(
                    "Unique (Reference)",
                    icon = icon("circle-half-stroke"),
                    br(),
                    tags$p("Reference items unlike any other category.",
                           style = "color: #475569; font-size: 16px; margin-bottom: 10px;"),
                    DT::dataTableOutput("gap_unique_items")
                  ),
                  tabPanel(
                    "Missing (Comparison)",
                    icon = icon("circle-minus"),
                    br(),
                    tags$p("Items in other categories that the reference does not cover.",
                           style = "color: #475569; font-size: 16px; margin-bottom: 10px;"),
                    DT::dataTableOutput("gap_missing_items")
                  ),
                  tabPanel(
                    "Cross-Category",
                    icon = icon("shuffle"),
                    br(),
                    tags$p("Items moderately similar across categories.",
                           style = "color: #475569; font-size: 16px; margin-bottom: 10px;"),
                    DT::dataTableOutput("gap_cross_policy")
                  )
                )
              )
            ),
            tabPanel(
              "Search",
              value = "search",
              conditionalPanel(
                condition = "output.has_documents == false",
                .tab_placeholder("cog", "Process documents in the ", .hl("Setup"), " tab first")
              ),
              conditionalPanel(
                condition = "output.has_documents == true && output.has_search_results == false",
                .tab_placeholder(
                  "search",
                  "Enter a search query and click ",
                  .hl("'Search'"),
                  " to see results"
                )
              ),
              conditionalPanel(
                condition = "output.has_documents == true && output.has_search_results == true",
                br(),
                uiOutput("search_method_indicator"),
                br(),
                DT::dataTableOutput("semantic_search_results")
              )
            ),
            tabPanel(
              "Sentiment",
              value = "sentiment",
              tabsetPanel(
                id = "sentiment_subtabs",
                tabPanel(
                  "Overall Sentiment",
                  value = "overall",
                  uiOutput("sentiment_overall_uiOutput")
                ),
                tabPanel(
                  "By Category",
                  value = "category",
                  uiOutput("sentiment_category_uiOutput")
                ),
                tabPanel(
                  "Document-Level",
                  value = "document",
                  uiOutput("sentiment_document_uiOutput")
                ),
                tabPanel(
                  "Emotion",
                  value = "emotion",
                  uiOutput("sentiment_emotion_uiOutput")
                )
              )
            ),
            tabPanel(
              "Groups",
              value = "clustering",
              tabsetPanel(
                id = "clustering_subtabs",
                tabPanel(
                  "Map",
                  br(),
                  conditionalPanel(
                    condition = "output.has_clusters == false",
                    .cluster_placeholder(
                      "circle-nodes",
                      "Similar documents sit near each other",
                      "Click 'Discover' to draw the map.")
                  ),
                  plotly::plotlyOutput("semantic_cluster_plot", height = "600px"),
                  br(),
                  uiOutput("clustering_quality_metrics")
                ),
                tabPanel(
                  "Table",
                  br(),
                  conditionalPanel(
                    condition = "output.has_clusters == false",
                    .cluster_placeholder(
                      "table-list",
                      "Each group with its size and key terms",
                      "Click 'Discover' to fill the table.")
                  ),
                  DT::dataTableOutput("semantic_cluster_table")
                ),
                tabPanel(
                  "Details",
                  br(),
                  conditionalPanel(
                    condition = "output.has_clusters == false",
                    .cluster_placeholder(
                      "magnifying-glass-chart",
                      "Terms and documents of one group",
                      "Click 'Discover', then pick a group.")
                  ),
                  conditionalPanel(
                    condition = "output.has_clusters == true",
                    selectInput("selected_cluster_group", "Select a group", choices = NULL),
                    uiOutput("cluster_group_summary"),
                    br(),
                    plotly::plotlyOutput("cluster_terms_plot", height = "400px"),
                    br(),
                    DT::dataTableOutput("cluster_sample_docs")
                  )
                )
              )
            )
          )
        )
      )
}

qualitative_coding_ui_content <- function() {
  tagList(
  div(
    class = "qc-project-bar",
    div(class = "qc-project-who",
        tags$label(`for` = "qc_coder_name", class = "sr-only", "Coder name"),
        textInput("qc_coder_name", NULL, value = "coder1", placeholder = "Coder name", width = "160px"),
        tags$span(class = "qc-save-status", role = "status", textOutput("qc_save_status", inline = TRUE))),
    div(class = "qc-project-actions",
        tags$label(`for` = "qc_project_file", class = "sr-only", "Open a saved coding project (.rds)"),
        tags$span(title = "Open project",
          fileInput("qc_project_file", NULL, accept = ".rds", buttonLabel = icon("folder-open"),
                    placeholder = "", width = "48px")),
        tags$span(title = "Save project",
          downloadButton("qc_project_download", NULL, class = "btn-default icon-btn", `aria-label` = "Save project")))
  ),
  tags$p(class = "qc-autosave-note", textOutput("qc_autosave_note", inline = TRUE)),
  uiOutput("qc_file_banner"),
  uiOutput("qc_restore_banner"),
  conditionalPanel("input.qual_coding_tabs != 'qc_labels'", uiOutput("qc_holdout_notice")),
  sidebarLayout(
    sidebarPanel(
      width = 3,
      class = "sidebar-panel qc-sidebar",
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_labels'",
        tags$h5(strong("Label the topics"), style = "color: #4269BF; margin-bottom: 10px;"),
        uiOutput("qc_labels_source"),
        textInput("qc_labels_context", "Texts are", placeholder = "e.g., survey responses from teachers"),
        selectizeInput("qc_labels_person", "Count by (ID column)", choices = c("None" = "None")),
        tags$p("With none, each document counts once. Pick an ID column, such as a person or source, to count distinct IDs.",
               class = "qc-tip"),
        actionButton("qc_labels_suggest", "Suggest Labels", class = "btn-primary btn-block", icon = .ai_mark()),
        tags$p("Each topic's label starts as the AI label. Keep it, pick another topic's label to merge, or type a new one.",
               class = "qc-tip"),
        tags$hr(),
        downloadButton("qc_labels_download", "Download Labels", class = "btn-default btn-block",
                       title = "One-sheet Excel file: custom_label to edit, coder2_check to pick agree or revise"),
        fileInput("qc_labels_upload", "Upload coded labels (.xlsx)", accept = ".xlsx"),
        tags$hr(),
        actionButton("qc_labels_confirm", "Confirm Themes", class = "btn-default btn-block",
                     title = "Cross-validated elastic net on words and on embeddings"),
        tags$hr(),
        actionButton("qc_labels_report", "Report Themes", class = "btn-default btn-block",
                     title = "Themes, counts and two representative quotes per theme"),
        downloadButton("qc_labels_report_download", "Download Report", class = "btn-default btn-block",
                       title = "Excel file with themes, quotes and sentences sheets"),
        tags$p("Topics with the same Custom Label merge into one theme.", class = "qc-tip")
      ),
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_ruling'",
        tags$h5(strong("Rule on the groups"), style = "color: #4269BF; margin-bottom: 10px;"),
        uiOutput("qc_src_groups"),
        conditionalPanel(
          condition = "output.has_qc_groups == false",
          NULL
        ),
        textAreaInput("qc_reflexivity", "Reflexivity statement", rows = 3, width = "100%",
                      placeholder = "Your background and expectations"),
        actionButton("qc_reflexivity_save", "Save", class = "btn-default btn-block"),
        conditionalPanel(
        condition = "output.has_qc_groups == true",
        hr(),
        uiOutput("qc_ruling_status"),
        textInput("qc_context", "Texts are", placeholder = "e.g., survey responses from teachers"),
        div(
          class = "qc-btn-row",
          actionButton("qc_show_ai_labels", "AI Labels", title = "Show AI labels for each group",
                       class = "btn-default", icon = .ai_mark()),
          actionButton("qc_close_round", "Close Round", class = "btn-primary")
        ),
        tags$p("Split re-runs a group; merge joins groups. Rounds end when every group is kept and none is added.",
               class = "qc-tip"),
        hr(),
        tags$h5(strong("New category"), style = "color: #4269BF; margin-bottom: 10px;"),
        actionButton("qc_read_loose", "Read Loose Units", class = "btn-default btn-block"),
        textInput("qc_new_label", "Label"),
        textAreaInput("qc_new_definition", "Definition", rows = 2, width = "100%"),
        textAreaInput("qc_new_units", "Unit IDs", rows = 2, width = "100%", placeholder = "doc3.2, doc7.1"),
        textAreaInput("qc_new_memo", "Memo", rows = 2, width = "100%"),
        div(
          class = "qc-btn-row",
          actionButton("qc_new_add", "Add Category", class = "btn-default"),
          downloadButton("qc_download_rulings", "Rulings", title = "Export rulings", class = "btn-default")
        ),
        uiOutput("qc_new_list")
        )
      ),
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_annotate'",
        tags$h5(strong("Annotate units"), style = "color: #4269BF; margin-bottom: 10px;"),
        tags$div(title = "Units in no group are loose.",
                 selectInput("qc_ann_source", "Show units from",
                             choices = c("Loose units (no group)" = "loose", "Blind holdout" = "holdout"))),
        textAreaInput("qc_ann_memo", "Memo on this unit", rows = 3, width = "100%"),
        actionButton("qc_ann_save_memo", "Save", class = "btn-default btn-block"),
        uiOutput("qc_ann_memo_list")
      ),
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_codebook'",
        tags$h5(strong("Build the codebook"), style = "color: #4269BF; margin-bottom: 10px;"),
        uiOutput("qc_src_codebook"),
        tags$div(title = "Columns: code, definition, optional example and theme",
                 fileInput("qc_codebook_file", "Upload codebook (CSV)", accept = c(".csv"))),
        actionButton("qc_add_code", "Add Code", class = "btn-primary btn-block"),
        conditionalPanel(
          condition = "output.has_generated_labels == true",
          actionButton("qc_seed_labels", "Use Topic Labels", class = "btn-primary btn-block")
        ),

        conditionalPanel(
          condition = "output.has_qc_codebook == true",
          tags$p(class = "qc-tip qc-export-links", "Export: ",
                 downloadLink("qc_download_qdpx", "Project",
                              title = "Export the whole project"))
        ),
        conditionalPanel(
          condition = "output.has_stm_model == true",
          tags$hr(),
          tags$h5(strong("Name topics with two coders"), style = "color: #4269BF; margin-bottom: 10px;"),
          tags$p("Each coder fills in the label column without seeing the other's.", class = "qc-tip"),
          downloadButton("qc_label_sheet", "Labels", title = "Export label sheet", class = "btn-default btn-block"),
          fileInput("qc_coder_labels", "Coder label sheets (CSV)", multiple = TRUE, accept = c(".csv"))
        ),
        tags$hr(),
        tags$h5(strong("Memo on a code"), style = "color: #4269BF; margin-bottom: 10px;"),
        selectInput("qc_cat_memo_code", "Code", choices = NULL),
        radioButtons("qc_cat_action", NULL, choices = c("Note" = "note", "Merge" = "merge", "Split" = "split", "Drop" = "drop"),
                     selected = "note", inline = TRUE),
        conditionalPanel("input.qc_cat_action == 'merge'", selectInput("qc_cat_merge_into", "Merge into", choices = NULL)),
        conditionalPanel("input.qc_cat_action == 'split'", textInput("qc_cat_split_name", "New code")),
        textAreaInput("qc_cat_memo", "Memo", rows = 3, width = "100%", placeholder = "Why this code, and what changed"),
        div(class = "qc-button-row",
            actionButton("qc_cat_memo_save", "Save", class = "btn-default btn-sm"),
            downloadButton("qc_download_memos", "Export", class = "btn-default btn-sm", icon = NULL, title = "Export all memos to a file")),
        uiOutput("qc_cat_memo_list")
      ),
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_ai'",
        tags$h5(strong("Configure AI coding"), style = "color: #4269BF; margin-bottom: 10px;"),
        uiOutput("qc_src_coding"),
        sliderInput("qc_max_codes", "Max codes per unit", min = 1, max = 5, value = 3, step = 1),
        sliderInput("qc_n_docs", "Rows to code", min = 1, max = 500, value = 20, step = 1),
        conditionalPanel(
          condition = "output.has_topic_assignments == true",
          tags$div(title = "Draw proportionally from each topic instead of taking the first documents",
                   checkboxInput("qc_stratify_by_topic", "Spread the sample across topics", value = TRUE))
        )
      ),
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_ai' || input.qual_coding_tabs == 'qc_labels'",
        tags$details(
          class = "ai-provider",
          tags$summary("AI provider", tags$span(class = "ai-provider-name")),
          radioButtons(
            "qc_provider", "AI provider",
            choices = .llm_provider_choices_local,
            selected = .llm_provider_default,
            inline = FALSE
          ),
          conditionalPanel(
            condition = "input.qc_provider == 'openai'",
            selectizeInput(
              "qc_openai_model", "OpenAI model",
              choices = c("GPT-6 Luna" = "gpt-6-luna"),
              selected = NULL,
              options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
            ),
            .password_input("qc_openai_api_key", "API key", placeholder = "sk-..."),
            conditionalPanel(
              condition = "output.has_openai_key",
              tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                icon("check-circle"), " Key stored. Enter new key to override.")
            )
          ),
          conditionalPanel(
            condition = "input.qc_provider == 'gemini'",
            selectizeInput(
              "qc_gemini_model", "Gemini model",
              choices = c("Gemini 3.5 Flash Lite (default, economy, lower agreement)" = "gemini-3.5-flash-lite", "Gemini 3.8 Flash" = "gemini-3.8-flash"),
              selected = NULL,
              options = list(create = TRUE, placeholder = "Default model", onInitialize = I("function() { this.setValue(\"\"); }"))
            ),
            .password_input("qc_gemini_api_key", "API key", placeholder = "AIza..."),
            conditionalPanel(
              condition = "output.has_gemini_key",
              tags$div(style = "color: #0C795A; font-size: var(--font-size-sm); margin-top: -8px; margin-bottom: 8px;",
                icon("check-circle"), " Key stored. Enter new key to override.")
            )
          )
        )
      ),
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_ai'",
        actionButton("qc_suggest", "Suggest Codes", class = "btn-primary btn-block", icon = .ai_mark())
      ),
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_ai' && output.has_qc_suggestions == true",
        tags$hr(),
        tags$h5(strong("Review suggestions"), style = "color: #4269BF; margin-bottom: 10px;"),
        tags$p(class = "qc-tip", "Double-click a code to correct it."),
        tags$label("Selected rows", class = "control-label"),
        div(
          class = "qc-btn-row",
          actionButton("qc_accept_selected", "Accept", class = "btn-primary"),
          actionButton("qc_reject_selected", "Reject", class = "btn-default"),
          actionButton("qc_reset_selected", "Reset", class = "btn-default")
        ),
        actionButton("qc_accept_pending", "Accept All", title = "Accept all pending suggestions", class = "btn-default btn-block"),
        tags$hr(style = "margin: 16px 0 12px;"),
        conditionalPanel(
          condition = "output.has_uncoded_units == true",
          tags$label("Units the codebook did not reach", class = "control-label"),
          uiOutput("qc_uncoded_summary"),
          actionButton("qc_cluster_uncoded", "Cluster Uncoded Units",
                       class = "btn-warning btn-block"),
          downloadButton("qc_download_uncoded", "Uncoded", title = "Export uncoded units", class = "btn-default btn-block"),
          tags$p("Read these for content the codebook misses. Clustering sends them to Topic Modeling for another round.",
                 style = "font-size: var(--font-size-sm); color: #475569; margin-top: 6px;"),
          tags$hr(style = "margin: 16px 0 12px;")
        ),
        tags$label("Export accepted", class = "control-label"),
        div(
          class = "qc-btn-row",
          downloadButton("qc_download_accepted_csv", "CSV", class = "btn-default"),
          downloadButton("qc_download_accepted_xlsx", "Excel", class = "btn-default")
        )
      ),
      conditionalPanel(
        condition = "input.qual_coding_tabs == 'qc_agree'",
        tags$h5(strong("Codebook"), style = "color: #4269BF; margin-bottom: 10px;"),
        actionButton("qc_lock_codebook", "Lock", class = "btn-default btn-block",
                     title = "Lock the codebook before confirmation coding"),
        uiOutput("qc_lock_status"),
        hr(),
        tags$h5(strong("Blind holdout"), style = "color: #4269BF; margin-bottom: 10px;"),
        uiOutput("qc_holdout_summary"),
        div(class = "qc-button-row qc-align-end",
            numericInput("qc_holdout_n", "Size", value = 50, min = 10, max = 500, step = 5),
            actionButton("qc_draw_holdout", "Draw", class = "btn-default btn-sm",
                         title = "Draw a holdout from units not opened yet")),
        tags$details(
          class = "qc-options",
          tags$summary("Options"),
          selectInput("qc_holdout_strata", "Spread across", choices = c("None" = "")),
          selectInput("qc_holdout_clusters", "Keep together", choices = c("None" = ""))
        ),
        hr(),
        tags$h5(strong("AI retest"), style = "color: #4269BF; margin-bottom: 10px;"),
        div(class = "qc-button-row",
            numericInput("qc_retest_runs", "Runs", value = 2, min = 2, max = 5, step = 1),
            numericInput("qc_retest_sample", if (is_remote) "Units (max 20)" else "Documents", value = 10, min = 2, max = if (is_remote) 20 else 100, step = 1)),
        actionButton("qc_run_retest", "Run Retest", class = "btn-primary btn-block", icon = .ai_mark()),
        hr(),
        tags$h5(strong("Agreement"), style = "color: #4269BF; margin-bottom: 10px;"),
        tags$div(title = "One coded export (CSV or Excel) per coder",
                 fileInput("qc_coder_files", "Coder files",
                           accept = c(".csv", ".xlsx", ".xls", ".txt"), multiple = TRUE)),
        actionButton("qc_run_agreement", "Compute Agreement", class = "btn-primary btn-block"),
        tags$details(
          class = "qc-options",
          tags$summary("Options"),
          checkboxInput("qc_include_own", "Include my codes", value = TRUE),
          checkboxInput("qc_agree_holdout_only", "Holdout units only", value = TRUE),
          checkboxInput("qc_include_ai", "Include AI codes on the holdout", value = FALSE),
          radioButtons(
            "qc_align", "Unit alignment",
            choices = c("Several codes per unit" = "presence",
                        "One code per unit" = "grid",
                        "Span overlap" = "coverage"),
            selected = "presence"
          ),
          conditionalPanel(
            condition = "input.qc_align != 'coverage'",
            radioButtons(
              "qc_agree_units", "Units",
              choices = c("Coded by every coder" = "intersection", "Any coder" = "union"),
              selected = "intersection"
            )
          )
        )
      )
    ),
    mainPanel(
      width = 9,
      uiOutput("qc_progress"),
      tabsetPanel(
        id = "qual_coding_tabs",
        selected = "qc_labels",
        tabPanel(
          "Labels",
          value = "qc_labels",
          div(
            style = "padding: 20px;",
            conditionalPanel(
              condition = "output.has_qc_labels == true",
              uiOutput("qc_labels_agreement"),
              DT::dataTableOutput("qc_labels_table"),
              uiOutput("qc_labels_editor"),
              uiOutput("qc_labels_confirmation"),
              uiOutput("qc_labels_report_view")
            ),
            conditionalPanel(
              condition = "output.has_qc_labels == false",
              .tab_placeholder(
                tags$i(class = "fas fa-tags", style = "font-size: 48px; color: #CBD5E1; margin-bottom: 20px; display: block;"),
                "Needs a topic model from ", .hl("Topic Modeling"), ", BERTopic or STM.",
                width = NULL
              )
            )
          )
        ),
        tabPanel(
          "Codebook",
          value = "qc_codebook",
          div(
            style = "padding: 20px;",
            conditionalPanel(
              condition = "output.has_qc_label_compare == true",
              h4("Coder Labels"),
              uiOutput("qc_label_compare_note"),
              DT::dataTableOutput("qc_label_compare_table"),
              actionButton("qc_use_agreed", "Use Agreed Labels", class = "btn-primary", style = "margin: 8px 0 20px;")
            ),
            DT::dataTableOutput("qc_codebook_table"),
            conditionalPanel(
              condition = "output.has_qc_themes == true",
              br(),
              h4("Themes"),
              DT::dataTableOutput("qc_themes_table")
            ),
            conditionalPanel(
              condition = "output.has_qc_codebook == true && output.qc_codebook_locked == false",
              tags$p("Double-click a cell to edit; click a row to read its extracts. Codes without definitions weaken AI suggestions.",
                     style = "font-size: 16px; color: #475569; margin-top: 10px;")
            ),
            uiOutput("qc_code_extracts"),
            conditionalPanel(
              condition = "output.has_qc_codebook == false && output.has_qc_label_compare == false",
              .tab_placeholder(
                tags$i(class = "fas fa-book", style = "font-size: 48px; color: #CBD5E1; margin-bottom: 20px; display: block;"),
                "Click ",
                .hl("'Add Code'"),
                " to start the codebook.",
                width = NULL
              )
            )
          )
        ),
        tabPanel(
          "Groups",
          value = "qc_ruling",
          div(
            style = "padding: 20px;",
            conditionalPanel(
              condition = "output.has_qc_groups == true",
              conditionalPanel(
                condition = "output.has_qc_alignment == true",
                h4("Change From Raw Clusters"),
                uiOutput("qc_align_note"),
                DT::dataTableOutput("qc_align_table"),
                br()
              ),
              uiOutput("qc_ruling_cards")
            ),
            conditionalPanel(
              condition = "output.has_qc_groups == false",
              .tab_placeholder(
                tags$i(class = "fas fa-layer-group", style = "font-size: 48px; color: #CBD5E1; margin-bottom: 20px; display: block;"),
                "Optional. Needs a topic model from ", .hl("Topic Modeling"), ".",
                width = NULL
              )
            )
          )
        ),
        tabPanel(
          "Annotate",
          value = "qc_annotate",
          div(
            style = "padding: 20px;",
            uiOutput("qc_ann_panel"),
            uiOutput("qc_ann_doc")
          )
        ),
        tabPanel(
          "AI Coding",
          value = "qc_ai",
          div(
            style = "padding: 20px;",
            conditionalPanel(
              condition = "output.has_qc_suggestions == true",
              uiOutput("qc_suggest_summary"),
              DT::dataTableOutput("qc_suggest_preview"),
              br(),
              h4("Review"),
              radioButtons("qc_review_view", NULL, choices = c("Table" = "table", "One unit" = "card"),
                           selected = "table", inline = TRUE),
              conditionalPanel("input.qc_review_view == 'table'", DT::dataTableOutput("qc_review_table")),
              conditionalPanel("input.qc_review_view == 'card'", uiOutput("qc_review_card"))
            ),
            conditionalPanel(
              condition = "output.has_qc_suggestions == false",
              .tab_placeholder(
                tags$i("✦", class = "icon-ai", `aria-hidden` = "true", style = "font-style: normal; font-size: 48px; opacity: 0.35; margin-bottom: 20px; display: block;"),
                "Click ", .hl("'Suggest Codes'"), " to code units with the codebook.",
                width = NULL
              )
            )
          )
        ),
        tabPanel(
          "Check",
          value = "qc_agree",
          div(
            style = "padding: 20px;",
            conditionalPanel(
              condition = "!(output.has_qc_agreement == false && output.has_qc_retest == false && output.has_qc_saturation == false && output.has_qc_cooccurrence == false)",
              class = "qc-check-view",
              radioButtons("qc_check_view", NULL, inline = TRUE,
                           choices = c("Agreement" = "agreement", "Saturation" = "saturation",
                                       "Co-occurrence" = "cooccurrence", "AI runs" = "ai"),
                           selected = "saturation")
            ),
            conditionalPanel(
              condition = "input.qc_check_view == 'agreement' && output.has_qc_agreement == false",
              tags$p(class = "qc-tip", "Combine coder files, then click 'Compute Agreement'.")
            ),
            conditionalPanel(
              condition = "input.qc_check_view == 'saturation' && output.has_qc_saturation == true",
              h4("Code Saturation"),
              uiOutput("qc_saturation_note"),
              plotly::plotlyOutput("qc_saturation_plot", height = "260px"),
              br()
            ),
            conditionalPanel(
              condition = "input.qc_check_view == 'cooccurrence' && output.has_qc_cooccurrence == true",
              h4("Code Co-occurrence"),
              tags$p(class = "qc-tip", "Units with both codes; c runs from 0 (never) to 1 (always)."),
              DT::dataTableOutput("qc_cooccurrence_table"),
              h4("Code Map"),
              tags$p(class = "qc-tip", "Bigger dots have more units; thicker lines mean higher c."),
              plotly::plotlyOutput("qc_code_map", height = "420px"),
              br()
            ),
            conditionalPanel(
              condition = "input.qc_check_view == 'cooccurrence' && output.has_qc_topic_by_code == true",
              h4("Topics by Code"),
              tags$p(class = "qc-tip", "Coded units by topic. Reread spread-out topics or codes."),
              DT::dataTableOutput("qc_topic_by_code_table"),
              br()
            ),
            conditionalPanel(
              condition = "input.qc_check_view == 'agreement'",
              conditionalPanel(
                condition = "output.has_qc_agreement == true",
                h4("Overall"),
                conditionalPanel(
                  condition = "input.qc_align == 'presence'",
                  tags$p("Each value is the mean across codes; Same set of codes is the share of units with identical code sets.",
                         class = "qc-tip")
                )
              ),
              DT::dataTableOutput("qc_agreement_overall"),
              conditionalPanel(
                condition = "output.has_qc_agreement == true",
                br(),
                h4("By Code")
              ),
              DT::dataTableOutput("qc_agreement_by_code"),
              conditionalPanel(
                condition = "output.has_qc_agreement == true",
                br(),
                h4("Disagreements")
              ),
              DT::dataTableOutput("qc_agreement_disagree")
            ),
            conditionalPanel(
              condition = "input.qc_check_view == 'ai'",
              conditionalPanel(
                condition = "output.has_qc_retest == true",
                br(),
                h4("AI Retest Stability")
              ),
              DT::dataTableOutput("qc_retest_table"),
              conditionalPanel(
                condition = "output.has_qc_ai_runs == true",
                br(),
                h4("AI Runs")
              ),
              DT::dataTableOutput("qc_ai_runs_table")
            ),
            conditionalPanel(
              condition = "output.has_qc_agreement == false && output.has_qc_retest == false && output.has_qc_saturation == false && output.has_qc_cooccurrence == false",
              .tab_placeholder(
                tags$i(class = "fas fa-balance-scale", style = "font-size: 48px; color: #CBD5E1; margin-bottom: 20px; display: block;"),
                "Combine coder files, then click ",
                .hl("'Compute Agreement'"),
                ".",
                width = NULL
              )
            )
          )
        )
      )
    )
  )
  )
}

# warm start for the hosted app
if (is_remote || nzchar(Sys.getenv("TEXTANALYSISR_WARM"))) {
  warm_start <- Sys.time()
  tabs <- list(
    "Lexical Analysis" = lexical_analysis_ui_content,
    "Semantic Analysis" = semantic_analysis_ui_content,
    "Topic Modeling" = topic_modeling_ui_content,
    "Qualitative Analysis" = qualitative_coding_ui_content
  )
  for (nm in names(tabs)) tryCatch(cached_ui(nm, tabs[[nm]]), error = function(e) NULL)
  for (pkg in c("quanteda", "stm", "plotly", "DT", "igraph", "visNetwork", "ggraph", "tidytext", "dplyr", "ggplot2")) {
    suppressWarnings(suppressMessages(requireNamespace(pkg, quietly = TRUE)))
  }
  message(sprintf("Warm start done in %.1f s", as.numeric(difftime(Sys.time(), warm_start, units = "secs"))))
  rm(warm_start, tabs)
}
