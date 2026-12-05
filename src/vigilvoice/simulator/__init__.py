"""Synthetic + out-of-sample adversarial fintech voice call stream generator."""

from vigilvoice.simulator.adversarial_gen import (
    SimulatedCall,
    generate_evaluation_dataset,
    generate_high_volume_turns,
)

__all__ = ["SimulatedCall", "generate_evaluation_dataset", "generate_high_volume_turns"]
