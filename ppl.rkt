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

;; Executions that filled BUY limit orders (type 4 or 5, direction 1), per bin
(define day-start 34200.0)   ; 9:30 AM
(define day-end   57600.0)   ; 4:00 PM
(define bin-seconds 10)

(define (execution-counts msgs)
  (define n-bins (exact-ceiling (/ (- day-end day-start) bin-seconds)))
  (define v (make-vector n-bins 0))
  (for ([m msgs])
    (when (and (memv (msg-type m) '(4 5)) (= (msg-dir m) 1))
      (define i (exact-floor (/ (- (msg-time m) day-start) bin-seconds)))
      (when (< -1 i n-bins)
        (vector-set! v i (add1 (vector-ref v i))))))
  (vector->list v))

(define real-counts (execution-counts msgs))
(printf "Bins: ~a, average executions per bin: ~a\n"
        (length real-counts) (exact->inexact (mean real-counts)))

;; Run SMC on the whole day
(define real-history '())
(void (smc (λ () (drifting-model real-counts
                                 #:prior-scale (/ (mean real-counts) 2.0)))
           1000
           #:on-step (λ (states)
                       (set! real-history (cons (summarize states) real-history)))))
(set! real-history (reverse real-history))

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

