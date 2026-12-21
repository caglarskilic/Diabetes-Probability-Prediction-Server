/*
 * CME 3205 - Operating Systems Assignment
 * Multi-Threaded k-Nearest Neighbors (k-NN) Diabetes Probability Prediction Server
 *
 * Compile on Linux:
 *   gcc GROUP_09_2022510090_2023510161_2024510115.c -o diabetes_server -Wall -Wextra -pthread -lm
 *
 * Run Server (Terminal 1):
 *   ./diabetes_server
 *
 * Connect via Telnet (Terminal 2):
 *   telnet localhost 60000
 */

#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * REQUIRED GLOBAL CONSTANTS / VARIABLES
 * ============================================================================ */

// TCP port for telnet connections (increment if OS holds TIME_WAIT)
int PORT_NUMBER = 60000;

// Maximum number of CSV records supported
int MAX_SAMPLES = 10000;

// Maximum number of input columns supported
int MAX_FEATURES = 100;

// Safe buffer upper bound for CSV token and user input parsing
int STRING_BUFFER_LIMIT = 100;

// Upper bound for attribute-level preprocessing threads
int PREPROC_THREAD_LIMIT = 128;

// Number of folds (and threads) for 10-Fold Cross Validation
int CV_FOLDS = 10;

/* ============================================================================
 * DATA STRUCTURES AND SHARED SERVER STATE
 * ============================================================================ */

typedef enum {
    COL_NUMERIC = 0,
    COL_CATEGORICAL_TARGET = 1
} ColumnType;

typedef struct {
    double distance;
    int outcome;
} Neighbor;

typedef struct {
    int col_index;
} NormThreadArg;

typedef struct {
    int fold_id;
    int start_idx;
    int end_idx; /* inclusive */
    int k;
} CVThreadArg;

typedef struct {
    int start_idx;
    int end_idx; /* exclusive */
    const double *query_norm;
    Neighbor *out_neighbors;
} PredThreadArg;

static const char *DATASET_FILENAME = "diabetes.csv";
static const char *NORMALIZED_FILENAME = "diabetes_normalized.csv";
static const int DEFAULT_CV_K = 5;
static const int PRED_WORKER_THREADS = 4;

/* Dynamically allocated dataset storage (contiguous row-major layout) */
static double *raw_features = NULL;
static double *norm_features = NULL;
static int *outcomes = NULL;
static char **col_names = NULL;
static ColumnType *col_types = NULL;
static double *min_vals = NULL;
static double *max_vals = NULL;
static int *zero_variance = NULL;

static int num_samples = 0;
static int total_cols = 0;
static int num_features = 0;

/* 10-Fold Cross Validation shared results */
static double *fold_accuracies = NULL;
static int total_cv_correct = 0;
static double overall_cv_accuracy = 0.0;

/* Synchronization primitives */
static pthread_mutex_t cv_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t console_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Server lifecycle state */
static volatile sig_atomic_t server_running = 1;
static int server_socket_fd = -1;

/* ============================================================================
 * UTILITY FUNCTIONS (TIMING, PARSING, SORTING, SIGNAL HANDLING)
 * ============================================================================ */

static double get_elapsed_ms(struct timespec start, struct timespec end) {
    return (double)(end.tv_sec - start.tv_sec) * 1000.0 +
           (double)(end.tv_nsec - start.tv_nsec) / 1000000.0;
}

static void handle_shutdown_signal(int sig) {
    (void)sig;
    server_running = 0;
}

/* Trim leading and trailing whitespace in place */
static void trim_whitespace(char *str) {
    if (!str) return;

    char *start = str;
    while (*start && isspace((unsigned char)*start)) {
        start++;
    }

    if (start != str) {
        memmove(str, start, strlen(start) + 1);
    }

    size_t len = strlen(str);
    while (len > 0 && isspace((unsigned char)str[len - 1])) {
        str[len - 1] = '\0';
        len--;
    }
}

/* Strictly parse a finite double value (rejects empty strings and trailing text) */
static bool parse_strict_double(const char *str, double *out_val) {
    if (!str || !out_val) return false;

    while (*str && isspace((unsigned char)*str)) {
        str++;
    }
    if (*str == '\0') return false;

    errno = 0;
    char *endptr = NULL;
    double val = strtod(str, &endptr);

    if (endptr == str || errno == ERANGE || isnan(val) || isinf(val)) {
        return false;
    }

    while (*endptr && isspace((unsigned char)*endptr)) {
        endptr++;
    }
    if (*endptr != '\0') {
        return false;
    }

    *out_val = val;
    return true;
}

/* Strictly parse an integer value (rejects decimals, empty strings, trailing text) */
static bool parse_strict_int(const char *str, int *out_val) {
    if (!str || !out_val) return false;

    while (*str && isspace((unsigned char)*str)) {
        str++;
    }
    if (*str == '\0') return false;

    errno = 0;
    char *endptr = NULL;
    long val = strtol(str, &endptr, 10);

    if (endptr == str || errno == ERANGE || val < INT_MIN || val > INT_MAX) {
        return false;
    }

    while (*endptr && isspace((unsigned char)*endptr)) {
        endptr++;
    }
    if (*endptr != '\0') {
        return false;
    }

    *out_val = (int)val;
    return true;
}

/* Split a CSV line strictly on commas (preserves empty fields for malformed detection) */
static int split_csv_line(const char *line, char **tokens, int max_tokens, int token_limit) {
    int count = 0;
    const char *p = line;

    while (1) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);

        if (count < max_tokens) {
            size_t copy_len = (len >= (size_t)token_limit) ? (size_t)(token_limit - 1) : len;
            memcpy(tokens[count], p, copy_len);
            tokens[count][copy_len] = '\0';
            trim_whitespace(tokens[count]);
        }
        count++;

        if (!comma) break;
        p = comma + 1;
    }

    return count;
}

/* Compute Euclidean distance between two normalized feature vectors from scratch */
static double euclidean_distance(const double *a, const double *b, int dims) {
    double sum_sq = 0.0;
    for (int m = 0; m < dims; m++) {
        double diff = a[m] - b[m];
        sum_sq += diff * diff;
    }
    return sqrt(sum_sq);
}

/* Custom stable O(N log N) Merge Sort for Neighbor arrays (implemented from scratch) */
static void merge_neighbors(Neighbor *arr, Neighbor *tmp, int left, int mid, int right) {
    int i = left;
    int j = mid + 1;
    int k = left;

    while (i <= mid && j <= right) {
        if (arr[i].distance <= arr[j].distance) {
            tmp[k++] = arr[i++];
        } else {
            tmp[k++] = arr[j++];
        }
    }
    while (i <= mid) {
        tmp[k++] = arr[i++];
    }
    while (j <= right) {
        tmp[k++] = arr[j++];
    }
    for (int idx = left; idx <= right; idx++) {
        arr[idx] = tmp[idx];
    }
}

static void merge_sort_neighbors(Neighbor *arr, Neighbor *tmp, int left, int right) {
    if (left >= right) return;
    int mid = left + (right - left) / 2;
    merge_sort_neighbors(arr, tmp, left, mid);
    merge_sort_neighbors(arr, tmp, mid + 1, right);
    merge_neighbors(arr, tmp, left, mid, right);
}

/* Free all allocated heap memory and close server socket cleanly */
static void cleanup_resources(void) {
    if (server_socket_fd >= 0) {
        close(server_socket_fd);
        server_socket_fd = -1;
    }

    if (col_names) {
        for (int i = 0; i < total_cols; i++) {
            free(col_names[i]);
        }
        free(col_names);
        col_names = NULL;
    }

    free(raw_features);
    raw_features = NULL;

    free(norm_features);
    norm_features = NULL;

    free(outcomes);
    outcomes = NULL;

    free(col_types);
    col_types = NULL;

    free(min_vals);
    min_vals = NULL;

    free(max_vals);
    max_vals = NULL;

    free(zero_variance);
    zero_variance = NULL;

    free(fold_accuracies);
    fold_accuracies = NULL;

    pthread_mutex_destroy(&cv_mutex);
    pthread_mutex_destroy(&console_mutex);
}

/* ============================================================================
 * STEP 1: DATASET PRESENCE CHECK, PARSING & COLUMN TYPE DETECTION
 * ============================================================================ */

static bool load_dataset(const char *filename) {
    printf("[SERVER] Checking dataset \"%s\"...\n", filename);

    FILE *fp = fopen(filename, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: Dataset file \"%s\" not found!\n", filename);
        return false;
    }

    size_t line_buf_size = (size_t)(MAX_FEATURES + 2) * (size_t)STRING_BUFFER_LIMIT;
    char *line_buf = (char *)malloc(line_buf_size);
    if (!line_buf) {
        fprintf(stderr, "ERROR: Memory allocation failed for CSV line buffer.\n");
        fclose(fp);
        return false;
    }

    /* Temporary token array for CSV splitting */
    char **tokens = (char **)calloc((size_t)(MAX_FEATURES + 1), sizeof(char *));
    if (!tokens) {
        fprintf(stderr, "ERROR: Memory allocation failed for CSV tokens.\n");
        free(line_buf);
        fclose(fp);
        return false;
    }
    for (int i = 0; i < MAX_FEATURES + 1; i++) {
        tokens[i] = (char *)malloc((size_t)STRING_BUFFER_LIMIT);
        if (!tokens[i]) {
            fprintf(stderr, "ERROR: Memory allocation failed for CSV token string.\n");
            for (int j = 0; j < i; j++) free(tokens[j]);
            free(tokens);
            free(line_buf);
            fclose(fp);
            return false;
        }
    }

    /* Read header line */
    if (!fgets(line_buf, (int)line_buf_size, fp)) {
        fprintf(stderr, "ERROR: Dataset file \"%s\" is empty!\n", filename);
        goto fail_load;
    }
    line_buf[strcspn(line_buf, "\r\n")] = '\0';

    /* Strip UTF-8 BOM if present */
    char *header_start = line_buf;
    if ((unsigned char)header_start[0] == 0xEF &&
        (unsigned char)header_start[1] == 0xBB &&
        (unsigned char)header_start[2] == 0xBF) {
        header_start += 3;
    }

    int parsed_cols = split_csv_line(header_start, tokens, MAX_FEATURES + 1, STRING_BUFFER_LIMIT);
    if (parsed_cols < 2) {
        fprintf(stderr, "ERROR: Dataset must contain at least 1 feature column and 1 target column.\n");
        goto fail_load;
    }
    if (parsed_cols > MAX_FEATURES) {
        fprintf(stderr, "ERROR: Column count (%d) exceeds MAX_FEATURES (%d).\n",
                parsed_cols, MAX_FEATURES);
        goto fail_load;
    }

    total_cols = parsed_cols;
    num_features = total_cols - 1;

    if (num_features > PREPROC_THREAD_LIMIT) {
        fprintf(stderr, "ERROR: Feature count (%d) exceeds PREPROC_THREAD_LIMIT (%d).\n",
                num_features, PREPROC_THREAD_LIMIT);
        goto fail_load;
    }

    /* Allocate memory-resident dataset structures */
    col_names = (char **)calloc((size_t)total_cols, sizeof(char *));
    col_types = (ColumnType *)calloc((size_t)total_cols, sizeof(ColumnType));
    raw_features = (double *)calloc((size_t)MAX_SAMPLES * (size_t)num_features, sizeof(double));
    norm_features = (double *)calloc((size_t)MAX_SAMPLES * (size_t)num_features, sizeof(double));
    outcomes = (int *)calloc((size_t)MAX_SAMPLES, sizeof(int));
    min_vals = (double *)calloc((size_t)num_features, sizeof(double));
    max_vals = (double *)calloc((size_t)num_features, sizeof(double));
    zero_variance = (int *)calloc((size_t)num_features, sizeof(int));
    fold_accuracies = (double *)calloc((size_t)CV_FOLDS, sizeof(double));

    if (!col_names || !col_types || !raw_features || !norm_features ||
        !outcomes || !min_vals || !max_vals || !zero_variance || !fold_accuracies) {
        fprintf(stderr, "ERROR: Failed to allocate memory for dataset matrices.\n");
        goto fail_load;
    }

    for (int c = 0; c < total_cols; c++) {
        col_names[c] = (char *)malloc((size_t)STRING_BUFFER_LIMIT);
        if (!col_names[c]) {
            fprintf(stderr, "ERROR: Failed to allocate memory for column name.\n");
            goto fail_load;
        }
        strncpy(col_names[c], tokens[c], (size_t)(STRING_BUFFER_LIMIT - 1));
        col_names[c][STRING_BUFFER_LIMIT - 1] = '\0';

        /* Detect numeric features vs binary categorical target column */
        if (c == total_cols - 1) {
            col_types[c] = COL_CATEGORICAL_TARGET;
        } else {
            col_types[c] = COL_NUMERIC;
        }
    }

    /* Read data rows */
    int line_number = 1;
    int skipped_rows = 0;
    num_samples = 0;

    while (fgets(line_buf, (int)line_buf_size, fp)) {
        line_number++;
        line_buf[strcspn(line_buf, "\r\n")] = '\0';

        /* Skip completely blank lines */
        char *check_blank = line_buf;
        while (*check_blank && isspace((unsigned char)*check_blank)) {
            check_blank++;
        }
        if (*check_blank == '\0') {
            continue;
        }

        if (num_samples >= MAX_SAMPLES) {
            fprintf(stderr, "[WARNING] Record limit MAX_SAMPLES (%d) reached. Remaining rows ignored.\n",
                    MAX_SAMPLES);
            break;
        }

        int field_count = split_csv_line(line_buf, tokens, MAX_FEATURES + 1, STRING_BUFFER_LIMIT);
        if (field_count != total_cols) {
            fprintf(stderr, "[WARNING] Malformed CSV at line %d (expected %d columns, got %d). Skipping.\n",
                    line_number, total_cols, field_count);
            skipped_rows++;
            continue;
        }

        bool row_valid = true;
        for (int c = 0; c < num_features; c++) {
            double val = 0.0;
            if (!parse_strict_double(tokens[c], &val)) {
                fprintf(stderr, "[WARNING] Non-numeric value \"%s\" at line %d, column \"%s\". Skipping row.\n",
                        tokens[c], line_number, col_names[c]);
                row_valid = false;
                break;
            }
            raw_features[(size_t)num_samples * (size_t)num_features + (size_t)c] = val;
        }

        if (!row_valid) {
            skipped_rows++;
            continue;
        }

        int target_val = 0;
        if (!parse_strict_int(tokens[total_cols - 1], &target_val) ||
            (target_val != 0 && target_val != 1)) {
            fprintf(stderr, "[WARNING] Invalid binary target \"%s\" at line %d. Expected 0 or 1. Skipping row.\n",
                    tokens[total_cols - 1], line_number);
            skipped_rows++;
            continue;
        }

        outcomes[num_samples] = target_val;
        num_samples++;
    }

    for (int i = 0; i < MAX_FEATURES + 1; i++) free(tokens[i]);
    free(tokens);
    free(line_buf);
    fclose(fp);

    if (num_samples == 0) {
        fprintf(stderr, "ERROR: No valid patient records found in \"%s\".\n", filename);
        return false;
    }

    printf("[OK] %d records, %d columns loaded (%d numeric features, 1 binary categorical target: %s).\n",
           num_samples, total_cols, num_features, col_names[total_cols - 1]);
    if (skipped_rows > 0) {
        printf("[SERVER] Skipped %d malformed row(s) during parsing.\n", skipped_rows);
    }

    return true;

fail_load:
    for (int i = 0; i < MAX_FEATURES + 1; i++) free(tokens[i]);
    free(tokens);
    free(line_buf);
    fclose(fp);
    return false;
}

/* ============================================================================
 * STEP 2: PARALLEL MIN-MAX NORMALIZATION (PER-ATTRIBUTE THREADS)
 * ============================================================================ */

static void *normalize_column_thread(void *arg) {
    NormThreadArg *task = (NormThreadArg *)arg;
    int col = task->col_index;

    double xmin = raw_features[col];
    double xmax = raw_features[col];

    for (int r = 1; r < num_samples; r++) {
        double val = raw_features[(size_t)r * (size_t)num_features + (size_t)col];
        if (val < xmin) xmin = val;
        if (val > xmax) xmax = val;
    }

    min_vals[col] = xmin;
    max_vals[col] = xmax;
    double range = xmax - xmin;

    if (fabs(range) < 1e-12) {
        /* Handle zero-variance column safely without division by zero */
        zero_variance[col] = 1;
        for (int r = 0; r < num_samples; r++) {
            norm_features[(size_t)r * (size_t)num_features + (size_t)col] = 0.0;
        }
        pthread_mutex_lock(&console_mutex);
        printf("[Thread %d | TID=%lu] %-25s: min=%.2f, max=%.2f -> WARNING: Zero variance (mapped to 0.0).\n",
               col, (unsigned long)pthread_self(), col_names[col], xmin, xmax);
        pthread_mutex_unlock(&console_mutex);
    } else {
        zero_variance[col] = 0;
        for (int r = 0; r < num_samples; r++) {
            double raw_val = raw_features[(size_t)r * (size_t)num_features + (size_t)col];
            norm_features[(size_t)r * (size_t)num_features + (size_t)col] = (raw_val - xmin) / range;
        }
        pthread_mutex_lock(&console_mutex);
        printf("[Thread %d | TID=%lu] %-25s: min=%.2f, max=%.2f -> Normalized.\n",
               col, (unsigned long)pthread_self(), col_names[col], xmin, xmax);
        pthread_mutex_unlock(&console_mutex);
    }

    return NULL;
}

static bool export_normalized_dataset(const char *filename) {
    FILE *fp = fopen(filename, "w");
    if (!fp) {
        fprintf(stderr, "ERROR: Could not create \"%s\" for writing.\n", filename);
        return false;
    }

    /* Write CSV header */
    for (int c = 0; c < total_cols; c++) {
        fprintf(fp, "%s%s", col_names[c], (c < total_cols - 1) ? "," : "\n");
    }

    /* Write normalized feature rows + untouched Outcome label */
    for (int r = 0; r < num_samples; r++) {
        for (int c = 0; c < num_features; c++) {
            fprintf(fp, "%.6f,", norm_features[(size_t)r * (size_t)num_features + (size_t)c]);
        }
        fprintf(fp, "%d\n", outcomes[r]);
    }

    fclose(fp);
    printf("[SERVER] Normalized dataset is saved as \"%s\".\n", filename);
    return true;
}

static bool run_parallel_normalization(void) {
    printf("[SERVER] Spawning %d attribute normalization threads...\n", num_features);

    pthread_t *threads = (pthread_t *)malloc((size_t)num_features * sizeof(pthread_t));
    NormThreadArg *args = (NormThreadArg *)malloc((size_t)num_features * sizeof(NormThreadArg));
    if (!threads || !args) {
        fprintf(stderr, "ERROR: Failed to allocate memory for normalization threads.\n");
        free(threads);
        free(args);
        return false;
    }

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    int created = 0;
    for (int c = 0; c < num_features; c++) {
        args[c].col_index = c;
        if (pthread_create(&threads[c], NULL, normalize_column_thread, &args[c]) != 0) {
            fprintf(stderr, "ERROR: pthread_create failed for normalization thread %d.\n", c);
            for (int j = 0; j < created; j++) {
                pthread_join(threads[j], NULL);
            }
            free(threads);
            free(args);
            return false;
        }
        created++;
    }

    for (int c = 0; c < created; c++) {
        pthread_join(threads[c], NULL);
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    printf("[SERVER] All preprocessing threads joined (%.2f ms).\n",
           get_elapsed_ms(t_start, t_end));

    free(threads);
    free(args);

    return export_normalized_dataset(NORMALIZED_FILENAME);
}

/* ============================================================================
 * STEP 3: PARALLEL 10-FOLD CROSS VALIDATION
 * ============================================================================ */

static void *cv_fold_thread(void *arg) {
    CVThreadArg *task = (CVThreadArg *)arg;
    int fold_id = task->fold_id;
    int start_idx = task->start_idx;
    int end_idx = task->end_idx;
    int k = task->k;

    int test_count = end_idx - start_idx + 1;
    int train_count = num_samples - test_count;

    if (test_count <= 0 || train_count <= 0) {
        pthread_mutex_lock(&cv_mutex);
        fold_accuracies[fold_id] = 0.0;
        pthread_mutex_unlock(&cv_mutex);
        return NULL;
    }

    Neighbor *neighbors = (Neighbor *)malloc((size_t)train_count * sizeof(Neighbor));
    Neighbor *tmp = (Neighbor *)malloc((size_t)train_count * sizeof(Neighbor));
    if (!neighbors || !tmp) {
        free(neighbors);
        free(tmp);
        pthread_mutex_lock(&console_mutex);
        fprintf(stderr, "[Fold Thread %d] ERROR: Memory allocation failed.\n", fold_id);
        pthread_mutex_unlock(&console_mutex);
        return NULL;
    }

    int effective_k = (k > train_count) ? train_count : k;
    int correct = 0;

    /* Evaluate every test sample in this fold against all training samples */
    for (int test_i = start_idx; test_i <= end_idx; test_i++) {
        const double *test_vec = &norm_features[(size_t)test_i * (size_t)num_features];
        int n_idx = 0;

        for (int train_j = 0; train_j < num_samples; train_j++) {
            if (train_j >= start_idx && train_j <= end_idx) {
                continue;
            }
            const double *train_vec = &norm_features[(size_t)train_j * (size_t)num_features];
            neighbors[n_idx].distance = euclidean_distance(test_vec, train_vec, num_features);
            neighbors[n_idx].outcome = outcomes[train_j];
            n_idx++;
        }

        merge_sort_neighbors(neighbors, tmp, 0, train_count - 1);

        int diabetic_votes = 0;
        for (int m = 0; m < effective_k; m++) {
            if (neighbors[m].outcome == 1) {
                diabetic_votes++;
            }
        }

        /* Majority rule: probability >= 50% predicts 1, otherwise 0 */
        int predicted_class = (diabetic_votes * 2 >= effective_k) ? 1 : 0;
        if (predicted_class == outcomes[test_i]) {
            correct++;
        }
    }

    free(neighbors);
    free(tmp);

    double fold_acc = ((double)correct / (double)test_count) * 100.0;

    /* Protect shared CV result array and global counter with mutex */
    pthread_mutex_lock(&cv_mutex);
    fold_accuracies[fold_id] = fold_acc;
    total_cv_correct += correct;
    pthread_mutex_unlock(&cv_mutex);

    pthread_mutex_lock(&console_mutex);
    printf("[Fold Thread %d | TID=%lu] Testing samples [%d..%d] -> Accuracy: %.2f%% (%d/%d)\n",
           fold_id, (unsigned long)pthread_self(), start_idx, end_idx, fold_acc, correct, test_count);
    pthread_mutex_unlock(&console_mutex);

    return NULL;
}

static bool run_parallel_cross_validation(int k) {
    int active_folds = (num_samples < CV_FOLDS) ? num_samples : CV_FOLDS;
    if (active_folds < 2) {
        fprintf(stderr, "ERROR: Not enough samples (%d) for cross validation.\n", num_samples);
        return false;
    }

    printf("[SERVER] Starting %d-Fold Cross Validation (k=%d) with %d threads...\n",
           active_folds, k, active_folds);

    pthread_t *threads = (pthread_t *)malloc((size_t)active_folds * sizeof(pthread_t));
    CVThreadArg *args = (CVThreadArg *)malloc((size_t)active_folds * sizeof(CVThreadArg));
    if (!threads || !args) {
        fprintf(stderr, "ERROR: Failed to allocate memory for CV threads.\n");
        free(threads);
        free(args);
        return false;
    }

    total_cv_correct = 0;
    int base_size = num_samples / active_folds;
    int remainder = num_samples % active_folds;
    int current_start = 0;

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    int created = 0;
    for (int f = 0; f < active_folds; f++) {
        int fold_size = base_size + (f < remainder ? 1 : 0);
        args[f].fold_id = f;
        args[f].start_idx = current_start;
        args[f].end_idx = current_start + fold_size - 1;
        args[f].k = k;
        current_start += fold_size;

        if (pthread_create(&threads[f], NULL, cv_fold_thread, &args[f]) != 0) {
            fprintf(stderr, "ERROR: pthread_create failed for CV fold %d.\n", f);
            for (int j = 0; j < created; j++) {
                pthread_join(threads[j], NULL);
            }
            free(threads);
            free(args);
            return false;
        }
        created++;
    }

    for (int f = 0; f < created; f++) {
        pthread_join(threads[f], NULL);
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);

    double acc_sum = 0.0;
    for (int f = 0; f < active_folds; f++) {
        acc_sum += fold_accuracies[f];
    }
    overall_cv_accuracy = acc_sum / (double)active_folds;

    printf("[SERVER] %d-Fold Cross Validation Completed in %.2f ms. Overall Accuracy: %.2f%% (%d/%d correct)\n",
           active_folds, get_elapsed_ms(t_start, t_end),
           overall_cv_accuracy, total_cv_correct, num_samples);

    free(threads);
    free(args);
    return true;
}

/* ============================================================================
 * STEP 4: PARALLEL PREDICTION & INTERACTIVE TELNET TCP SERVER
 * ============================================================================ */

static void *prediction_distance_thread(void *arg) {
    PredThreadArg *task = (PredThreadArg *)arg;
    for (int i = task->start_idx; i < task->end_idx; i++) {
        const double *rec_vec = &norm_features[(size_t)i * (size_t)num_features];
        task->out_neighbors[i].distance =
            euclidean_distance(task->query_norm, rec_vec, num_features);
        task->out_neighbors[i].outcome = outcomes[i];
    }
    return NULL;
}

static bool compute_distances_parallel(const double *query_norm, Neighbor *out_neighbors) {
    int worker_count = PRED_WORKER_THREADS;
    if (worker_count > num_samples) {
        worker_count = num_samples;
    }
    if (worker_count < 1) {
        worker_count = 1;
    }

    pthread_t *threads = (pthread_t *)malloc((size_t)worker_count * sizeof(pthread_t));
    PredThreadArg *args = (PredThreadArg *)malloc((size_t)worker_count * sizeof(PredThreadArg));
    if (!threads || !args) {
        free(threads);
        free(args);
        /* Fallback to single-threaded computation */
        for (int i = 0; i < num_samples; i++) {
            const double *rec_vec = &norm_features[(size_t)i * (size_t)num_features];
            out_neighbors[i].distance = euclidean_distance(query_norm, rec_vec, num_features);
            out_neighbors[i].outcome = outcomes[i];
        }
        return true;
    }

    int base = num_samples / worker_count;
    int rem = num_samples % worker_count;
    int cursor = 0;
    int created = 0;

    for (int t = 0; t < worker_count; t++) {
        int chunk = base + (t < rem ? 1 : 0);
        args[t].start_idx = cursor;
        args[t].end_idx = cursor + chunk;
        args[t].query_norm = query_norm;
        args[t].out_neighbors = out_neighbors;
        cursor += chunk;

        if (pthread_create(&threads[t], NULL, prediction_distance_thread, &args[t]) != 0) {
            for (int j = 0; j < created; j++) {
                pthread_join(threads[j], NULL);
            }
            free(threads);
            free(args);
            return false;
        }
        created++;
    }

    for (int t = 0; t < created; t++) {
        pthread_join(threads[t], NULL);
    }

    free(threads);
    free(args);
    return true;
}

/* Reliably send all bytes over TCP socket */
static bool send_all(int sock_fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(sock_fd, buf + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR && server_running) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

/* Format and send text to telnet client */
static bool send_fmt(int sock_fd, const char *fmt, ...) {
    char stack_buf[1024];
    va_list args;

    va_start(args, fmt);
    int needed = vsnprintf(stack_buf, sizeof(stack_buf), fmt, args);
    va_end(args);

    if (needed < 0) return false;
    if ((size_t)needed < sizeof(stack_buf)) {
        return send_all(sock_fd, stack_buf, (size_t)needed);
    }

    char *heap_buf = (char *)malloc((size_t)needed + 1);
    if (!heap_buf) return false;

    va_start(args, fmt);
    vsnprintf(heap_buf, (size_t)needed + 1, fmt, args);
    va_end(args);

    bool ok = send_all(sock_fd, heap_buf, (size_t)needed);
    free(heap_buf);
    return ok;
}

/*
 * Read a single line from a telnet client safely:
 * - Strips Telnet IAC control sequences (0xFF ...)
 * - Enforces STRING_BUFFER_LIMIT to prevent buffer overflows
 * - Returns:
 *     >= 0 : length of trimmed line
 *     -1   : client disconnected or socket error
 *     -2   : input exceeded STRING_BUFFER_LIMIT (remainder flushed cleanly)
 */
static int read_client_line(int sock_fd, char *buf, int buf_limit) {
    int pos = 0;
    bool overflow = false;
    int iac_skip = 0;
    bool prev_iac = false;

    while (1) {
        unsigned char ch = 0;
        ssize_t n = recv(sock_fd, &ch, 1, 0);
        if (n < 0) {
            if (errno == EINTR) {
                if (!server_running) return -1;
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return -1; /* Client disconnected */
        }

        /* Filter out Telnet IAC protocol negotiation bytes */
        if (iac_skip > 0) {
            iac_skip--;
            continue;
        }
        if (prev_iac) {
            prev_iac = false;
            if (ch == 251 || ch == 252 || ch == 253 || ch == 254) {
                iac_skip = 1; /* WILL/WONT/DO/DONT have 1 extra option byte */
            }
            continue;
        }
        if (ch == 255) { /* IAC byte */
            prev_iac = true;
            continue;
        }

        if (ch == '\r') {
            continue;
        }
        if (ch == '\n') {
            break;
        }
        if (ch == '\0') {
            continue;
        }

        if (pos < buf_limit - 1) {
            buf[pos++] = (char)ch;
        } else {
            overflow = true;
        }
    }

    buf[pos] = '\0';
    if (overflow) {
        return -2;
    }

    trim_whitespace(buf);
    return (int)strlen(buf);
}

static void handle_client_session(int client_fd, const struct sockaddr_in *client_addr) {
    char ip_str[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &client_addr->sin_addr, ip_str, sizeof(ip_str));
    printf("[SERVER] Telnet client connected from %s:%d\n", ip_str, ntohs(client_addr->sin_port));

    char *input_buf = (char *)malloc((size_t)STRING_BUFFER_LIMIT);
    double *raw_query = (double *)malloc((size_t)num_features * sizeof(double));
    double *norm_query = (double *)malloc((size_t)num_features * sizeof(double));
    Neighbor *neighbors = (Neighbor *)malloc((size_t)num_samples * sizeof(Neighbor));
    Neighbor *tmp_sort = (Neighbor *)malloc((size_t)num_samples * sizeof(Neighbor));

    if (!input_buf || !raw_query || !norm_query || !neighbors || !tmp_sort) {
        send_fmt(client_fd, "ERROR: Internal server memory allocation failure.\r\n");
        goto end_session;
    }

    /* Welcome banner */
    if (!send_fmt(client_fd,
                  "\r\nWELCOME TO DIABETES PROBABILITY PREDICTION SERVER\r\n"
                  "Dataset: %s (%d records | %d-Fold CV Accuracy: %.2f%%)\r\n\r\n",
                  DATASET_FILENAME, num_samples,
                  (num_samples < CV_FOLDS) ? num_samples : CV_FOLDS,
                  overall_cv_accuracy)) {
        goto end_session;
    }

    bool continue_session = true;
    while (continue_session && server_running) {
        /* 1. Prompt and validate k */
        int k = 0;
        while (1) {
            if (!send_fmt(client_fd, "Enter number of nearest neighbors k (1-%d):\r\n> ", num_samples)) {
                goto end_session;
            }

            int r = read_client_line(client_fd, input_buf, STRING_BUFFER_LIMIT);
            if (r == -1) goto end_session;
            if (r == -2) {
                send_fmt(client_fd, "ERROR: Input too long (max %d chars). Please try again.\r\n",
                         STRING_BUFFER_LIMIT - 1);
                continue;
            }
            if (r == 0) {
                send_fmt(client_fd, "ERROR: Input cannot be empty. Enter an integer between 1 and %d.\r\n",
                         num_samples);
                continue;
            }
            if (!parse_strict_int(input_buf, &k) || k < 1 || k > num_samples) {
                send_fmt(client_fd, "ERROR: Invalid k value! Please enter an integer strictly in [1, %d].\r\n",
                         num_samples);
                continue;
            }
            break;
        }

        /* 2. Prompt and validate all patient attributes against [xmin, xmax] */
        if (!send_fmt(client_fd, "\r\nEnter patient attributes within valid dataset bounds.\r\n")) {
            goto end_session;
        }

        for (int c = 0; c < num_features; c++) {
            while (1) {
                if (!send_fmt(client_fd, "%s (%g - %g):\r\n> ",
                              col_names[c], min_vals[c], max_vals[c])) {
                    goto end_session;
                }

                int r = read_client_line(client_fd, input_buf, STRING_BUFFER_LIMIT);
                if (r == -1) goto end_session;
                if (r == -2) {
                    send_fmt(client_fd, "ERROR: Input too long (max %d chars). Please try again.\r\n",
                             STRING_BUFFER_LIMIT - 1);
                    continue;
                }
                if (r == 0) {
                    send_fmt(client_fd, "ERROR: %s cannot be empty. Please enter a numeric value.\r\n",
                             col_names[c]);
                    continue;
                }

                double val = 0.0;
                if (!parse_strict_double(input_buf, &val)) {
                    send_fmt(client_fd, "ERROR: \"%s\" is not a valid number for %s.\r\n",
                             input_buf, col_names[c]);
                    continue;
                }
                if (val < min_vals[c] || val > max_vals[c]) {
                    send_fmt(client_fd,
                             "ERROR: %s value (%g) is out of bounds! Must be within [%g, %g].\r\n",
                             col_names[c], val, min_vals[c], max_vals[c]);
                    continue;
                }

                raw_query[c] = val;
                break;
            }
        }

        /* 3. Normalize user inputs using stored min/max metadata */
        for (int c = 0; c < num_features; c++) {
            if (zero_variance[c]) {
                norm_query[c] = 0.0;
            } else {
                norm_query[c] = (raw_query[c] - min_vals[c]) / (max_vals[c] - min_vals[c]);
            }
        }

        /* Send normalized input vector */
        if (!send_fmt(client_fd, "\r\nNormalized Input Vector:\r\n[")) goto end_session;
        for (int c = 0; c < num_features; c++) {
            if (!send_fmt(client_fd, "%.4f%s", norm_query[c], (c < num_features - 1) ? ", " : "]\r\n\r\n")) {
                goto end_session;
            }
        }

        /* 4. Calculate Euclidean distances across all records (parallelized) */
        if (!send_fmt(client_fd, "Calculating %dD Euclidean Distances across %d records...\r\n\r\n",
                      num_features, num_samples)) {
            goto end_session;
        }

        struct timespec p_start, p_end;
        clock_gettime(CLOCK_MONOTONIC, &p_start);

        if (!compute_distances_parallel(norm_query, neighbors)) {
            send_fmt(client_fd, "ERROR: Distance calculation failed on server.\r\n");
            goto end_session;
        }
        merge_sort_neighbors(neighbors, tmp_sort, 0, num_samples - 1);

        clock_gettime(CLOCK_MONOTONIC, &p_end);

        /* 5. Count diabetic neighbors among top k and send results */
        int diabetic_count = 0;
        if (!send_fmt(client_fd, "Top %d Nearest Neighbors:\r\n", k)) goto end_session;

        for (int i = 0; i < k; i++) {
            if (neighbors[i].outcome == 1) {
                diabetic_count++;
            }
            if (!send_fmt(client_fd, "#%d Distance: %.4f | Outcome: %d (%s)\r\n",
                          i + 1,
                          neighbors[i].distance,
                          neighbors[i].outcome,
                          neighbors[i].outcome == 1 ? "Diabetic" : "Non-Diabetic")) {
                goto end_session;
            }
        }

        double diabetes_prob = ((double)diabetic_count / (double)k) * 100.0;

        printf("[SERVER] Prediction served to %s:%d | k=%d | Diabetic=%d/%d (%.2f%%) | %.2f ms\n",
               ip_str, ntohs(client_addr->sin_port), k, diabetic_count, k,
               diabetes_prob, get_elapsed_ms(p_start, p_end));

        if (!send_fmt(client_fd,
                      "\r\nDIABETES PREDICTION RESULTS:\r\n"
                      "Diabetic Neighbors: %d/%d\r\n"
                      "Calculated Diabetes Probability: %.2f%%\r\n\r\n"
                      "Do you want to perform another prediction? (y/N):\r\n> ",
                      diabetic_count, k, diabetes_prob)) {
            goto end_session;
        }

        int r = read_client_line(client_fd, input_buf, STRING_BUFFER_LIMIT);
        if (r <= 0) {
            continue_session = false;
        } else if (tolower((unsigned char)input_buf[0]) == 'y' &&
                   (input_buf[1] == '\0' ||
                    (tolower((unsigned char)input_buf[1]) == 'e' &&
                     tolower((unsigned char)input_buf[2]) == 's' &&
                     input_buf[3] == '\0'))) {
            continue_session = true;
            send_fmt(client_fd, "\r\n");
        } else {
            continue_session = false;
        }
    }

    send_fmt(client_fd,
             "\r\nThank you for using DIABETES PROBABILITY PREDICTION SERVER!\r\n"
             "Good Bye!\r\n");

end_session:
    free(input_buf);
    free(raw_query);
    free(norm_query);
    free(neighbors);
    free(tmp_sort);
    printf("[SERVER] Telnet client %s:%d disconnected.\n", ip_str, ntohs(client_addr->sin_port));
}

static bool start_tcp_server(void) {
    server_socket_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_socket_fd < 0) {
        perror("ERROR: socket() failed");
        return false;
    }

    int opt = 1;
    if (setsockopt(server_socket_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
        perror("WARNING: setsockopt(SO_REUSEADDR) failed");
    }

    struct sockaddr_in server_addr;
    memset(&server_addr, 0, sizeof(server_addr));
    server_addr.sin_family = AF_INET;
    server_addr.sin_addr.s_addr = htonl(INADDR_ANY);

    /* Attempt to bind on PORT_NUMBER; increment if port is busy / in TIME_WAIT */
    bool bound = false;
    int max_port_attempts = 10;
    for (int attempt = 0; attempt < max_port_attempts; attempt++) {
        server_addr.sin_port = htons((uint16_t)PORT_NUMBER);
        if (bind(server_socket_fd, (struct sockaddr *)&server_addr, sizeof(server_addr)) == 0) {
            bound = true;
            break;
        }
        if (errno == EADDRINUSE) {
            fprintf(stderr, "[WARNING] Port %d is in use. Trying port %d...\n",
                    PORT_NUMBER, PORT_NUMBER + 1);
            PORT_NUMBER++;
        } else {
            perror("ERROR: bind() failed");
            return false;
        }
    }

    if (!bound) {
        fprintf(stderr, "ERROR: Failed to bind to any available TCP port.\n");
        return false;
    }

    if (listen(server_socket_fd, 5) < 0) {
        perror("ERROR: listen() failed");
        return false;
    }

    printf("[SERVER] Listening on port %d... Waiting for telnet client...\n", PORT_NUMBER);
    printf("[SERVER] Press Ctrl+C to shut down the server cleanly.\n");

    while (server_running) {
        struct sockaddr_in client_addr;
        socklen_t client_len = sizeof(client_addr);

        int client_fd = accept(server_socket_fd, (struct sockaddr *)&client_addr, &client_len);
        if (client_fd < 0) {
            if (errno == EINTR) {
                if (!server_running) break;
                continue;
            }
            perror("[SERVER] accept() error");
            continue;
        }

        handle_client_session(client_fd, &client_addr);
        close(client_fd);
    }

    printf("\n[SERVER] Shutdown signal received. Cleaning up and exiting cleanly...\n");
    return true;
}

/* ============================================================================
 * MAIN ENTRY POINT
 * ============================================================================ */

int main(void) {
    /* Ignore SIGPIPE so abrupt telnet disconnects never terminate the server */
    signal(SIGPIPE, SIG_IGN);

    /* Configure SIGINT / SIGTERM without SA_RESTART for clean shutdown */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    /* Step 1: Load and validate diabetes.csv */
    if (!load_dataset(DATASET_FILENAME)) {
        cleanup_resources();
        return EXIT_FAILURE;
    }

    /* Step 2: Parallel Min-Max normalization & export diabetes_normalized.csv */
    if (!run_parallel_normalization()) {
        cleanup_resources();
        return EXIT_FAILURE;
    }

    /* Step 3: Parallel 10-Fold Cross Validation (k = 5) */
    if (!run_parallel_cross_validation(DEFAULT_CV_K)) {
        cleanup_resources();
        return EXIT_FAILURE;
    }

    /* Step 4: Start interactive Telnet TCP server */
    if (!start_tcp_server()) {
        cleanup_resources();
        return EXIT_FAILURE;
    }

    cleanup_resources();
    return EXIT_SUCCESS;
}