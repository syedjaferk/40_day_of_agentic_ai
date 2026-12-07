"""A circuit breaker stops you from calling a service that is down. A fake clock makes the timing easy to see."""


class CircuitBreaker:
    def __init__(self, threshold, cooldown, clock):
        self.threshold = threshold      # how many failures in a row open the circuit
        self.cooldown = cooldown        # seconds to stay open
        self.clock = clock              # a function that returns the current time
        self.failures = 0
        self.opened_at = 0
        self.state = "closed"           # closed = normal, open = fail fast, half-open = one trial call

    def call(self, fn):
        if self.state == "open":
            if self.clock() - self.opened_at < self.cooldown:
                raise RuntimeError("circuit open: failing fast without calling the service")
            self.state = "half-open"    # cooldown is over: allow ONE trial call
        try:
            result = fn()
        except Exception:
            self.failures += 1
            if self.state == "half-open" or self.failures >= self.threshold:
                self.state = "open"
                self.opened_at = self.clock()
            raise
        self.failures = 0
        self.state = "closed"           # a success closes the circuit
        return result


now = 0                                  # our fake clock, in seconds
service_up = False
service_calls = 0
breaker = CircuitBreaker(threshold=3, cooldown=30, clock=lambda: now)


def service():
    global service_calls
    service_calls += 1
    if not service_up:
        raise ConnectionError("connection refused")
    return "ok"


def attempt(label):
    try:
        result = breaker.call(service)
    except Exception as err:
        result = f"{type(err).__name__}: {err}"
    print(f"t={now:>3}s  {label:<28} state={breaker.state:<9} -> {result}")


for i in range(1, 6):
    attempt(f"call {i} (service down)")
now = 10
attempt("call 6 (cooldown not over)")
print(f"        the service was really called {service_calls} times so far")
now = 31
attempt("call 7 (trial, still down)")
service_up = True
now = 70
attempt("call 8 (trial, service back)")
attempt("call 9")
