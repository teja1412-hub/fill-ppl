#lang racket
(require (rename-in math/distributions [sample dist-sample]))
(require rackunit)
(require racket/control)

(random-seed 42)

;; ================= The language =================

;; sample: draw a random value from a distribution
(define (sample dist) (dist-sample dist))

;; observe: delegates to whatever handler the current engine installed
(define current-observe-handler
  (make-parameter
   (λ (dist value state) (error "observe called outside an inference engine"))))

;; state is optional: lets a model report its current hidden value
(define (observe dist value [state #f])
  ((current-observe-handler) dist value state))

;; ================= Helpers =================

;; log(sum(exp(xs))) computed safely
(define (log-sum-exp xs)
  (define m (apply max xs))
  (if (= m -inf.0)
      -inf.0
      (+ m (log (for/sum ([x xs]) (exp (- x m)))))))

;; turn log weights into proportions that sum to 1
(define (normalize log-ws)
  (define total (log-sum-exp log-ws))
  (for/list ([lw log-ws]) (exp (- lw total))))

(define (weighted-mean vals weights)
  (for/sum ([v vals] [w weights]) (* v w)))

;; effective sample size from normalized weights
(define (ess weights)
  (/ 1.0 (for/sum ([w weights]) (* w w))))

;; ================= Importance sampling =================

(define (importance-sampling model n)
  (define results
    (for/list ([i n])
      (define log-w 0.0)                       ; this run's log weight
      (define answer
        (parameterize ([current-observe-handler
                        (λ (dist value state)
                          (set! log-w (+ log-w (pdf dist value #t))))])
          (model)))                            ; run the model once
      (cons answer log-w)))
  (values (map car results)                    ; the answers
          (normalize (map cdr results))))      ; their normalized weights

;; ================= Coin model =================

(define (coin-model)
  (define bias (sample (uniform-dist 0 1)))    ; unknown bias
  (observe (bernoulli-dist bias) 1.0)          ; heads
  (observe (bernoulli-dist bias) 1.0)          ; heads
  (observe (bernoulli-dist bias) 0.0)          ; tails
  bias)

;; ================= Run it =================

(define-values (answers weights) (importance-sampling coin-model 10000))
(weighted-mean answers weights)    ; should be about 0.6
(ess weights)                      ; how many of the 10,000 runs "count"

(check-= (weighted-mean answers weights) 0.6 0.02)



;; ================= SMC =================

;; A particle is either paused at an observe, or done
(struct paused (k log-w state))   ; k = the rest of the run; log-w = this observe's log prob; state = whatever the model reported
(struct done (value))        ; the model finished and returned value


;; Start a run: go until the first observe (→ paused) or the end (→ done)
(define (start model)
  (reset (done (model))))

;; Resume a paused run: go until the next observe or the end
(define (resume p)
  ((paused-k p) (void)))


;; Pick n particles, each chosen with probability equal to its weight
(define (resample particles weights)
  (define n (length particles))
  (define pv (list->vector particles))
  (define indices (dist-sample (discrete-dist (range n) weights) n))
  (for/list ([i indices]) (vector-ref pv i)))


(define (smc model n #:on-step [on-step void] #:on-weights [on-weights void])
  (parameterize ([current-observe-handler
                  (λ (dist value state)
                    (shift k (paused k (pdf dist value #t) state)))])
    (let loop ([particles (for/list ([i n]) (start model))])
      (cond
        [(andmap done? particles)
         (map done-value particles)]
        [else
         (define weights (normalize (map paused-log-w particles)))
         (on-weights weights)
         (define chosen (resample particles weights))
         (on-step (map paused-state chosen))   ; report this step's states
         (loop (map resume chosen))]))))

;; ================= Test 1: SMC on the coin model =================
(define coin-smc (smc coin-model 10000))
(define (mean xs) (/ (apply + xs) (length xs)))
(mean coin-smc)                                ; should be about 0.6
(check-= (mean coin-smc) 0.6 0.02)

;; ================= Test 2: the constant-rate model against the exact answer =================
;; The model: one unknown rate; each second's count is Poisson(rate)
(define (constant-rate-model counts)
  (define rate (sample (gamma-dist 2.0 1.0)))   ; prior: shape 2, scale 1
  (for ([c counts])
    (observe (poisson-dist rate) c))
  rate)

;; Fake data: 50 seconds from a true rate of 4
(define counts (dist-sample (poisson-dist 4.0) 50))

;; Exact answer: prior Gamma(shape a, rate b) → posterior Gamma(a + S, b + n)
(define a 2.0)
(define b 1.0)                                  ; scale 1 = rate 1
(define S (apply + counts))
(define n-sec (length counts))
(define exact-mean (/ (+ a S) (+ b n-sec)))

;; SMC
(define rate-smc (smc (λ () (constant-rate-model counts)) 2000))

exact-mean
(mean rate-smc)
(length (remove-duplicates rate-smc))           ; how many distinct values survived
(check-= (mean rate-smc) exact-mean 0.15)

;; ================= Block 5: drifting model on fake data =================
(require plot)

;; Fake data: the rate drifts each second; counts come from the current rate
(define (generate-drifting-data n-seconds start-rate drift)
  (let loop ([i 0] [rate start-rate] [rates '()] [cs '()])
    (if (= i n-seconds)
        (values (reverse rates) (reverse cs))
        (let* ([new-rate (* rate (exp (dist-sample (normal-dist 0 drift))))]
               [c (dist-sample (poisson-dist new-rate))])
          (loop (add1 i) new-rate (cons new-rate rates) (cons c cs))))))

;; The model: same story, run backwards by SMC
(define (drifting-model cs #:prior-scale [prior-scale 2.0])
  (let loop ([rate (sample (gamma-dist 2.0 prior-scale))] [cs cs])
    (if (null? cs)
        rate
        (let ([new-rate (* rate (exp (sample (normal-dist 0 0.1))))])
          (observe (poisson-dist new-rate) (car cs) new-rate)  ; report the rate
          (loop new-rate (cdr cs))))))

;; Mean and 90% range of a list of particle values
(define (summarize xs)
  (define sorted (sort xs <))
  (define n (length sorted))
  (list (mean xs)
        (list-ref sorted (exact-floor (* 0.05 n)))
        (list-ref sorted (exact-floor (* 0.95 n)))))

;; Generate 200 seconds of data from a known drifting rate
(define-values (true-rates fake-counts) (generate-drifting-data 200 5.0 0.1))

;; Run SMC, recording a summary at every step
(define history '())
(void (smc (λ () (drifting-model fake-counts)) 1000
           #:on-step (λ (states)
                       (set! history (cons (summarize states) history)))))
(set! history (reverse history))   ; oldest first

;; Coverage: how often the true rate falls inside the 90% range
(define coverage
  (/ (for/sum ([s history] [r true-rates])
       (if (<= (second s) r (third s)) 1 0))
     (length true-rates)))
(exact->inexact coverage)   ; ideally around 0.9

;; Plot: true rate vs. SMC's estimate and 90% range
(plot-file (list
       (lines (for/list ([t (in-naturals)] [r true-rates]) (vector t r))
              #:label "true rate" #:color "black" #:width 2)
       (lines (for/list ([t (in-naturals)] [s history]) (vector t (first s)))
              #:label "SMC mean" #:color "red")
       (lines (for/list ([t (in-naturals)] [s history]) (vector t (second s)))
              #:label "5%" #:color "pink" #:style 'dot)
       (lines (for/list ([t (in-naturals)] [s history]) (vector t (third s)))
              #:label "95%" #:color "pink" #:style 'dot))
      "drifting-tracking.png"
      #:x-label "second" #:y-label "rate (orders/sec)")

;; ================= Benchmark: importance sampling vs. SMC =================

;; Importance sampling's ESS as the data gets longer
(for ([L '(10 25 50 100 200)])
  (define-values (ans ws)
    (importance-sampling (λ () (drifting-model (take fake-counts L))) 1000))
  (printf "Importance sampling, ~a seconds: ESS = ~a of 1000\n" L (ess ws)))

;; SMC's ESS at every step over the full 200 seconds
(define smc-ess '())
(void (smc (λ () (drifting-model fake-counts)) 1000
           #:on-weights (λ (ws) (set! smc-ess (cons (ess ws) smc-ess)))))
(printf "SMC over 200 seconds: average ESS = ~a, lowest = ~a\n"
        (mean smc-ess) (apply min smc-ess))

;; ================= Real data, part 1 =================

(define msg-file  "data/AAPL_2012-06-21_34200000_57600000_message_1.csv")
(define book-file "data/AAPL_2012-06-21_34200000_57600000_orderbook_1.csv")

;; One row of the message file
(struct msg (time type id size price dir))

(define (parse-line line)
  (map string->number (string-split line ",")))

(define (read-messages path)
  (for/list ([line (file->lines path)])
    (define f (parse-line line))
    (msg (first f) (second f) (third f) (fourth f) (fifth f) (sixth f))))

(define msgs (read-messages msg-file))
(printf "Messages: ~a\n" (length msgs))

;; How many of each event type
(for ([t '(1 2 3 4 5 7)])
  (printf "Type ~a: ~a\n" t (count (λ (m) (= (msg-type m) t)) msgs)))

;; Visible executions that filled BUY limit orders (type 4, direction 1), per bin
(define day-start 34200.0)   ; 9:30 AM
(define day-end   57600.0)   ; 4:00 PM
(define bin-seconds 10)

(define (execution-counts msgs)
  (define n-bins (exact-ceiling (/ (- day-end day-start) bin-seconds)))
  (define v (make-vector n-bins 0))
  (for ([m msgs])
    (when (and (memv (msg-type m) '(4)) (= (msg-dir m) 1))
      (define i (exact-floor (/ (- (msg-time m) day-start) bin-seconds)))
      (when (< -1 i n-bins)
        (vector-set! v i (add1 (vector-ref v i))))))
  (vector->list v))

(define real-counts (execution-counts msgs))
(printf "Bins: ~a, average executions per bin: ~a\n"
        (length real-counts) (exact->inexact (mean real-counts)))

;; Run SMC on the whole day, or load the saved results if they exist
(define cache-file "data/smc-cache.rktd")

(define-values (real-history real-states-v)
  (if (file-exists? cache-file)
      (let ([c (file->value cache-file)])
        (values (first c) (list->vector (second c))))
      (let ([hist '()] [sts '()])
        (void (smc (λ () (drifting-model real-counts
                                         #:prior-scale (/ (mean (take real-counts 1170)) 2.0)))
                   1000
                   #:on-step (λ (states)
                               (set! hist (cons (summarize states) hist))
                               (set! sts (cons (take states 100) sts)))))
        (define h (reverse hist))
        (define s (reverse sts))
        (with-output-to-file cache-file (λ () (write (list h s))))
        (values h (list->vector s)))))

;; Plot inferred activity over the day (x-axis in hours)
(define (bin->hour i) (+ 9.5 (/ (* i bin-seconds) 3600.0)))

(plot-file (list
            (points (for/list ([i (in-naturals)] [c real-counts]) (vector (bin->hour i) c))
                    #:label "observed count" #:color "gray" #:size 2)
            (lines (for/list ([i (in-naturals)] [s real-history]) (vector (bin->hour i) (first s)))
                   #:label "SMC mean" #:color "red")
            (lines (for/list ([i (in-naturals)] [s real-history]) (vector (bin->hour i) (second s)))
                   #:label "5%" #:color "pink" #:style 'dot)
            (lines (for/list ([i (in-naturals)] [s real-history]) (vector (bin->hour i) (third s)))
                   #:label "95%" #:color "pink" #:style 'dot))
           "aapl-activity.png"
           #:x-label "hour of day" #:y-label "buy-side executions per 10 s"
           #:y-max 80)
(define (variance xs)
  (define m (mean xs))
  (/ (for/sum ([x xs]) (sqr (- x m))) (length xs)))
(printf "Variance-to-mean ratio: ~a\n"
        (exact->inexact (/ (variance real-counts) (mean real-counts))))

;; ================= Real data, part 2: fill outcomes and predictions =================

;; Order book rows (level 1): best ask price/size, best bid price/size
(struct book (ask-p ask-s bid-p bid-s))
(define books
  (list->vector
   (for/list ([line (file->lines book-file)])
     (define f (parse-line line))
     (book (first f) (second f) (third f) (fourth f)))))
(define msgv (list->vector msgs))
(printf "Rows match: ~a\n" (= (vector-length books) (vector-length msgv)))

;; First visible execution time for each order ID
(define first-exec (make-hash))
(for ([m msgs])
  (when (and (= (msg-type m) 4) (not (hash-has-key? first-exec (msg-id m))))
    (hash-set! first-exec (msg-id m) (msg-time m))))

(define T 10.0)   ; fill window in seconds (one bin)

;; First full cancellation time for each order ID
(define first-cancel (make-hash))
(for ([m msgs])
  (when (and (= (msg-type m) 3) (not (hash-has-key? first-cancel (msg-id m))))
    (hash-set! first-cancel (msg-id m) (msg-time m))))

;; Did the owner cancel this order within T, before any execution?
(define (self-cancelled? m)
  (define cx (hash-ref first-cancel (msg-id m) #f))
  (define ex (hash-ref first-exec (msg-id m) #f))
  (and cx
       (<= (- cx (msg-time m)) T)
       (or (not ex) (< cx ex))))

;; Average size of buy-side executions, to convert shares ahead → executions needed
(define avg-exec-size
  (exact->inexact
   (mean (for/list ([m msgs]
                    #:when (and (memv (msg-type m) '(4)) (= (msg-dir m) 1)))
           (msg-size m)))))

;; One record per new buy order joining the existing best bid
(struct rec (time bin ahead k filled id))
(define records
  (for/list ([i (in-range 1 (vector-length msgv))]
             #:when (let ([m (vector-ref msgv i)]
                          [b (vector-ref books (sub1 i))])
                      (and (= (msg-type m) 1) (= (msg-dir m) 1)
                           (= (msg-price m) (book-bid-p b))
                           (>= (msg-time m) (+ day-start bin-seconds))
                           (<= (msg-time m) (- day-end T))
                           (not (self-cancelled? m)))))
    (define m (vector-ref msgv i))
    (define ahead (book-bid-s (vector-ref books (sub1 i))))
    (define ex (hash-ref first-exec (msg-id m) #f))
    (rec (msg-time m)
         (exact-floor (/ (- (msg-time m) day-start) bin-seconds))
         ahead
         (add1 (exact-floor (/ ahead avg-exec-size)))
         (and ex (<= (- ex (msg-time m)) T) #t)
      (msg-id m))))

;; Train on the morning, test on the afternoon
(define split-time 45900.0)   ; 12:45 PM
(define train (filter (λ (r) (< (rec-time r) split-time)) records))
(define test  (filter (λ (r) (>= (rec-time r) split-time)) records))
(define (filled->num r) (if (rec-filled r) 1 0))
(printf "Orders at best bid: ~a (train ~a, test ~a)\n"
        (length records) (length train) (length test))
(printf "Fraction filled within ~a s: ~a\n" T
        (exact->inexact (mean (map filled->num records))))
(printf "Average execution size: ~a shares\n" avg-exec-size)

;; P(at least k executions in the window) given a rate per 10-second bin
(define (p-fill rate k) (- 1.0 (cdf (poisson-dist rate) (- k 1))))

;; --- The four predictors ---

;; 1. Simple frequency: fill rate in the morning for orders needing k executions (capped at 10)
(define (k-bucket r) (min (rec-k r) 10))
(define overall-train-rate (exact->inexact (mean (map filled->num train))))
(define freq-table
  (for/hash ([g (group-by k-bucket train)])
    (values (k-bucket (first g)) (exact->inexact (mean (map filled->num g))))))
(define (pred-freq r) (hash-ref freq-table (k-bucket r) overall-train-rate))

;; 2. Fixed rate: one rate estimated from the morning bins
(define split-bin (exact-floor (/ (- split-time day-start) bin-seconds)))
(define fixed-rate (exact->inexact (mean (take real-counts split-bin))))
(define (pred-fixed r) (p-fill fixed-rate (rec-k r)))

;; 3. Plug-in SMC: the particles' average rate from the previous bin
(define (prev-states r) (vector-ref real-states-v (sub1 (rec-bin r))))
(define (pred-plugin r) (p-fill (mean (prev-states r)) (rec-k r)))

;; 4. Full SMC: average the fill probability over the particles
(define (pred-full r)
  (mean (for/list ([s (prev-states r)]) (p-fill s (rec-k r)))))

;; --- Scoring ---
(define (pairs pred recs)
  (for/list ([r recs]) (cons (pred r) (filled->num r))))
(define (brier ps)
  (mean (for/list ([p ps]) (sqr (- (car p) (cdr p))))))

(define ps-freq   (pairs pred-freq test))
(define ps-fixed  (pairs pred-fixed test))
(define ps-plugin (pairs pred-plugin test))
(define ps-full   (pairs pred-full test))

(printf "\nBrier scores on the afternoon (lower is better):\n")
(printf "  Simple frequency: ~a\n" (brier ps-freq))
(printf "  Fixed rate:       ~a\n" (brier ps-fixed))
(printf "  Plug-in SMC:      ~a\n" (brier ps-plugin))
(printf "  Full SMC:         ~a\n" (brier ps-full))

;; --- Calibration plot ---
(define (calibration ps)
  (for/list ([g (group-by (λ (p) (min 9 (exact-floor (* 10 (car p))))) ps)])
    (vector (mean (map car g)) (exact->inexact (mean (map cdr g))))))

(plot-file (list
            (function (λ (x) x) 0 1 #:color "gray" #:style 'dot #:label "perfect")
            (points (calibration ps-full)  #:color "red"  #:sym 'fullcircle #:label "Full SMC")
            (points (calibration ps-fixed) #:color "blue" #:sym 'fulltriangle #:label "Fixed rate"))
           "calibration.png"
           #:x-min 0 #:x-max 1 #:y-min 0 #:y-max 1
           #:x-label "predicted fill probability" #:y-label "fraction actually filled")

;; ================= Simulation-based fill prediction, with cancellations =================

;; Real sizes of visible buy-side executions
(define exec-sizes
  (list->vector
   (for/list ([m msgs] #:when (and (= (msg-type m) 4) (= (msg-dir m) 1)))
     (msg-size m))))

;; Cancelled volume at the best bid during the morning (types 2 and 3, buy side)
(define train-cancel-volume
  (for/sum ([i (in-range 1 (vector-length msgv))])
    (define m (vector-ref msgv i))
    (if (and (memv (msg-type m) '(2 3)) (= (msg-dir m) 1)
             (< (msg-time m) split-time)
             (= (msg-price m) (book-bid-p (vector-ref books (sub1 i)))))
        (msg-size m)
        0)))

;; Average queue size at the best bid during the morning
(define train-avg-bid-size
  (exact->inexact
   (mean (for/list ([i (in-range (vector-length msgv))]
                    #:when (< (msg-time (vector-ref msgv i)) split-time))
           (book-bid-s (vector-ref books i))))))

;; q: fraction of best-bid shares cancelled within one 10-second window
(define q (min 0.95 (exact->inexact
                     (/ train-cancel-volume (* split-bin train-avg-bid-size)))))
(printf "\nCancellation fraction per 10 s at best bid (q): ~a\n" q)

;; One simulated window: real execution sizes vs. shares effectively ahead
(define (sim-fill rate ahead cancel?)
  (define n (exact-round (dist-sample (poisson-dist rate))))
  (define executed
    (for/sum ([i n]) (vector-ref exec-sizes (random (vector-length exec-sizes)))))
  (> executed (if cancel? (* ahead (- 1 q)) ahead)))

;; Predictors: one simulated window per particle (full SMC), or 100 windows (fixed rate)
(define ((pred-smc-sim cancel?) r)
  (exact->inexact
   (mean (for/list ([s (prev-states r)])
           (if (sim-fill s (rec-ahead r) cancel?) 1 0)))))

(define ((pred-fixed-sim cancel?) r)
  (exact->inexact
   (mean (for/list ([i 100])
           (if (sim-fill fixed-rate (rec-ahead r) cancel?) 1 0)))))

(define ps-smc-sim         (pairs (pred-smc-sim #f) test))
(define ps-smc-sim-cancel  (pairs (pred-smc-sim #t) test))
(define ps-fixed-sim-cancel (pairs (pred-fixed-sim #t) test))
(define ps-constant        (pairs (λ (r) overall-train-rate) test))

(printf "\nBrier scores with simulation (lower is better):\n")
(printf "  Constant (morning fill rate): ~a\n" (brier ps-constant))
(printf "  Full SMC, sim, no cancels:    ~a\n" (brier ps-smc-sim))
(printf "  Full SMC, sim + cancels:      ~a\n" (brier ps-smc-sim-cancel))
(printf "  Fixed rate, sim + cancels:    ~a\n" (brier ps-fixed-sim-cancel))

(plot-file (list
            (function (λ (x) x) 0 1 #:color "gray" #:style 'dot #:label "perfect")
            (points (calibration ps-full) #:color "red" #:sym 'fullcircle
                    #:label "Full SMC (formula)")
            (points (calibration ps-smc-sim-cancel) #:color "darkgreen" #:sym 'fullsquare
                    #:label "Full SMC (sim + cancels)"))
           "calibration-sim.png"
           #:x-min 0 #:x-max 1 #:y-min 0 #:y-max 1
           #:x-label "predicted fill probability" #:y-label "fraction actually filled")

;; ================= Order-level queue tracking: cancellations ahead =================

;; Replay the day on the buy side, keeping, for each price, the live orders resting there.
;; When a new buy order arrives, record which orders (and how many shares) are ahead of it.
(define live (make-hash))            ; price -> list of live order IDs (newest first)
(define remaining (make-hash))       ; order ID -> remaining shares
(define ahead-snapshot (make-hash))  ; new order's ID -> list of (ID . shares) ahead of it

(define (remove-live! price id)
  (hash-update! live price (λ (l) (remove id l)) '()))

(for ([m msgs] #:when (= (msg-dir m) 1))
  (case (msg-type m)
    [(1) ; new order: snapshot everyone already at this price, then join the queue
     (hash-set! ahead-snapshot (msg-id m)
                (for/list ([id (hash-ref live (msg-price m) '())])
                  (cons id (hash-ref remaining id 0))))
     (hash-update! live (msg-price m) (λ (l) (cons (msg-id m) l)) '())
     (hash-set! remaining (msg-id m) (msg-size m))]
    [(2) ; partial cancellation: fewer shares left
     (hash-update! remaining (msg-id m) (λ (s) (- s (msg-size m))) 0)]
    [(3) ; full cancellation: leaves the queue
     (remove-live! (msg-price m) (msg-id m))
     (hash-remove! remaining (msg-id m))]
    [(4) ; visible execution: fewer shares; leaves the queue if fully filled
     (hash-update! remaining (msg-id m) (λ (s) (- s (msg-size m))) 0)
     (when (<= (hash-ref remaining (msg-id m) 0) 0)
       (remove-live! (msg-price m) (msg-id m)))]
    [else (void)]))

;; Shares ahead of record r that were cancelled within T (before being executed)
(define (cancelled-ahead r)
  (for/sum ([p (hash-ref ahead-snapshot (rec-id r) '())])
    (define id (car p))
    (define cx (hash-ref first-cancel id #f))
    (define ex (hash-ref first-exec id #f))
    (if (and cx (<= (- cx (rec-time r)) T) (or (not ex) (< cx ex)))
        (max 0 (cdr p))
        0)))

;; q-ahead: fraction of the shares ahead that get cancelled within T, measured on the morning
(define q-ahead
  (exact->inexact
   (/ (for/sum ([r train]) (cancelled-ahead r))
      (max 1 (for/sum ([r train]) (rec-ahead r))))))
(printf "\nFraction of shares ahead cancelled within ~a s (q-ahead): ~a\n" T q-ahead)

;; Simulation with a given cancellation fraction
(define (sim-fill-q rate ahead qq)
  (define n (exact-round (dist-sample (poisson-dist rate))))
  (define executed
    (for/sum ([i n]) (vector-ref exec-sizes (random (vector-length exec-sizes)))))
  (> executed (* ahead (- 1 qq))))

(define (pred-smc-qahead r)
  (exact->inexact
   (mean (for/list ([s (prev-states r)])
           (if (sim-fill-q s (rec-ahead r) q-ahead) 1 0)))))

(define (pred-fixed-qahead r)
  (exact->inexact
   (mean (for/list ([i 100])
           (if (sim-fill-q fixed-rate (rec-ahead r) q-ahead) 1 0)))))

(define ps-smc-qahead   (pairs pred-smc-qahead test))
(define ps-fixed-qahead (pairs pred-fixed-qahead test))

(printf "\nBrier scores with measured cancellations ahead:\n")
(printf "  Full SMC, sim + q-ahead:   ~a\n" (brier ps-smc-qahead))
(printf "  Fixed rate, sim + q-ahead: ~a\n" (brier ps-fixed-qahead))

(plot-file (list
            (function (λ (x) x) 0 1 #:color "gray" #:style 'dot #:label "perfect")
            (points (calibration ps-smc-sim) #:color "red" #:sym 'fullcircle
                    #:label "Full SMC (sim, no cancels)")
            (points (calibration ps-smc-qahead) #:color "darkgreen" #:sym 'fullsquare
                    #:label "Full SMC (sim + q-ahead)"))
           "calibration-qahead.png"
           #:x-min 0 #:x-max 1 #:y-min 0 #:y-max 1
           #:x-label "predicted fill probability" #:y-label "fraction actually filled")