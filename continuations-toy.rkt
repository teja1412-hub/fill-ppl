#lang racket
(require racket/control)

;; ================= Example 1 =================
(reset (+ 1 (shift k (k 10))))

;; ================= Example 2 =================
(reset (+ 1 (shift k (list (k 10) (k 20)))))

;; ================= Example 3 =================
(define saved (reset (+ 1 (shift k k))))
(saved 5)     ; → 6
(saved 100)   ; → 101

;; ================= Example 4 =================
(define (pause-here) (shift k k))

(define (toy)
  (displayln "start")
  (define x (pause-here))
  (displayln (format "resumed with ~a" x))
  (* x 10))

(define saved2 (reset (toy)))   ; prints "start", then pauses
(saved2 1)                      ; prints "resumed with 1", returns 10
(saved2 2)                      ; prints "resumed with 2", returns 20

;; ================= Example 5 =================
(define (two-pauses)
  (define a (shift k k))   ; pause #1
  (displayln a)
  (define b (shift k k))   ; pause #2
  (+ a b))

(define p1 (reset (two-pauses)))  ; paused at #1
(define p2 (p1 5))                ; prints 5, runs to pause #2, returns it
(p2 10)                           ; → 15
(p2 20)                           ; → 25