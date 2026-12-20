# Diabetes Probability Prediction Server

A multi-threaded **k-Nearest Neighbors (k-NN)** diabetes probability prediction server implemented from scratch in **C** for Linux. Built using POSIX threads (`pthreads`) and raw TCP sockets without any external machine learning libraries, the server handles parallel data normalization, concurrent 10-Fold Cross Validation, and interactive real-time predictions over `telnet`.

## Key Features

- **Robust CSV Parsing & Validation:** Dynamically loads `diabetes.csv` with capacity checks (`MAX_SAMPLES`, `MAX_FEATURES`), UTF-8 BOM handling, malformed row skipping, and numeric vs. binary target column detection.
- **Parallel Min-Max Normalization:** Spawns dedicated attribute-level POSIX threads (one per numeric feature) to compute column-wise min/max bounds, normalize values into `[0, 1]`, handle zero-variance columns safely (`xmin == xmax`), and export `diabetes_normalized.csv`.
- **Concurrent 10-Fold Cross Validation:** Evaluates baseline k-NN accuracy (`k = 5`) across 10 concurrent worker threads. Threads read the normalized feature matrix concurrently without lock contention and synchronize shared accuracy updates via `pthread_mutex_t`.
- **From-Scratch k-NN & Sorting:** Implements 8-dimensional Euclidean distance calculation (parallelized across worker threads during live predictions) and a custom, thread-safe $O(N \log N)$ Merge Sort.
- **Interactive TCP / Telnet Server:** Listens on port `60000` (with `SO_REUSEADDR` and automatic port incrementing if `TIME_WAIT` holds the port), filters Telnet IAC negotiation bytes, strictly validates `k` and feature bounds against `[xmin, xmax]`, and handles abrupt disconnects (`SIGPIPE`) and graceful shutdowns (`SIGINT` / `SIGTERM`) with zero memory leaks.

## Dataset

Uses the Pima Indians Diabetes dataset (`diabetes.csv` — 768 patient records, 9 columns):

| Column | Type | Description |
| :--- | :--- | :--- |
| `Pregnancies` | Numeric | Number of times pregnant |
| `Glucose` | Numeric | Plasma glucose concentration |
| `BloodPressure` | Numeric | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Numeric | Triceps skin fold thickness (mm) |
| `Insulin` | Numeric | 2-Hour serum insulin (mu U/ml) |
| `BMI` | Numeric | Body mass index |
| `DiabetesPedigreeFunction` | Numeric | Diabetes pedigree function |
| `Age` | Numeric | Age in years |
| `Outcome` | Binary Target | `1` = Diabetic, `0` = Non-Diabetic (excluded from normalization) |

## Architecture & Concurrency Model

1. **Startup & Loading:** Main thread parses `diabetes.csv` into contiguous row-major dynamic arrays.
2. **Preprocessing Phase:** Spawns `N` feature threads (`N = 8`). Each thread writes strictly to its own column slice (race-free by design), joined before exporting `diabetes_normalized.csv`.
3. **Validation Phase:** Spawns `10` fold worker threads. Each thread holds out its disjoint fold as the test set and evaluates against the remaining 9 folds. `cv_mutex` protects writes to `fold_accuracies[]` and `total_cv_correct`; `console_mutex` prevents interleaved logs.
4. **Serving Phase:** Opens a TCP socket on port `60000`, accepts `telnet` sessions, parallelizes distance calculations across 4 worker threads, and returns the normalized vector, top-`k` nearest neighbors, and calculated diabetes probability.

## Prerequisites

- Linux environment (tested on Fedora Linux)
- `gcc` with POSIX threads and math library support
- `telnet` client (`sudo dnf install telnet` on Fedora / `sudo apt install telnet` on Debian/Ubuntu)

## Build & Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/caglarskilic/Diabetes-Probability-Prediction-Server.git](https://github.com/caglarskilic/Diabetes-Probability-Prediction-Server.git)
   cd Diabetes-Probability-Prediction-Server
   ```

2. **Compile:**
   *(Replace `<source_file>.c` with the actual `.c` filename in the directory)*
   ```bash
   gcc <source_file>.c -o diabetes_server -Wall -Wextra -pthread -lm
   ```

3. **Start the server (Terminal 1):**
   Make sure `diabetes.csv` is in the same directory:
   ```bash
   ./diabetes_server
   ```

4. **Connect via Telnet (Terminal 2):**
   ```bash
   telnet localhost 60000
   ```

## Sample Output

### Server Console
```text
[SERVER] Checking dataset "diabetes.csv"...
[OK] 768 records, 9 columns loaded (8 numeric features, 1 binary categorical target: Outcome).
[SERVER] Spawning 8 attribute normalization threads...
[Thread 0 | TID=...] Pregnancies              : min=0.00, max=17.00 -> Normalized.
...
[SERVER] All preprocessing threads joined (0.42 ms).
[SERVER] Normalized dataset is saved as "diabetes_normalized.csv".
[SERVER] Starting 10-Fold Cross Validation (k=5) with 10 threads...
[Fold Thread 0 | TID=...] Testing samples [0..76] -> Accuracy: 74.03% (57/77)
...
[SERVER] 10-Fold Cross Validation Completed in 14.80 ms. Overall Accuracy: 74.35% (571/768 correct)
[SERVER] Listening on port 60000... Waiting for telnet client...
```

### Telnet Client Session
```text
WELCOME TO DIABETES PROBABILITY PREDICTION SERVER
Dataset: diabetes.csv (768 records | 10-Fold CV Accuracy: 74.35%)

Enter number of nearest neighbors k (1-768):
> 5

Enter patient attributes within valid dataset bounds.
Pregnancies (0 - 17):
> 2
Glucose (0 - 199):
> 148
...

Normalized Input Vector:
[0.1176, 0.7437, 0.5902, 0.3535, 0.0000, 0.5007, 0.2344, 0.4833]

Calculating 8D Euclidean Distances across 768 records...

Top 5 Nearest Neighbors:
#1 Distance: 0.1421 | Outcome: 1 (Diabetic)
#2 Distance: 0.1689 | Outcome: 1 (Diabetic)
#3 Distance: 0.1804 | Outcome: 0 (Non-Diabetic)
#4 Distance: 0.1950 | Outcome: 1 (Diabetic)
#5 Distance: 0.2012 | Outcome: 0 (Non-Diabetic)

DIABETES PREDICTION RESULTS:
Diabetic Neighbors: 3/5
Calculated Diabetes Probability: 60.00%

Do you want to perform another prediction? (y/N):
> n
```

## Course Info

Developed for **CME 3205 – Operating Systems** at Dokuz Eylül University, Department of Computer Engineering.

## GROUP 09
- Murathan ALDEMİR
- Samet Çağlar KILIÇ
- Samet ŞENTÜRK