"""Reuse the frozen paired scorer. Outputs go here, never to the original experiment."""
import safe_guard as guard
import score
score.HERE=guard.HERE
score.load=guard.load
score.assess=guard.assess
if __name__=='__main__':score.compare()
