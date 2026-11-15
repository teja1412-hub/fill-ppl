#lang racket
(require (rename-in math/distributions [sample dist-sample]))
(require rackunit)

;; ================= The language =================

;; sample: draw a random value from a distribution
(define (sample dist) (dist-sample dist))

;; observe: delegates to whatever handler the current engine installed
(define current-observe-handler
  (make-parameter
   (λ (dist value) (error "observe called outside an inference engine"))))

(define (observe dist value)
  ((current-observe-handler) dist value))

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
                        (λ (dist value)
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