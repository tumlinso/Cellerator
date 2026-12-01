"""Integration checks for the documented cellular framework scenarios."""
import unittest

from tests.framework.scenarios import (
    cellular_ai, extracellular_coupling, stochastic_history, trajectory_training,
)


class FrameworkScenarioTests(unittest.TestCase):
    def test_sparse_regulation_routes_a_population_signal(self):
        cellular_ai.main()

    def test_finite_bath_conserves_species_across_model_steps(self):
        extracellular_coupling.run()

    def test_jump_process_records_its_event_history(self):
        stochastic_history.main()

    def test_shared_trajectory_training_matches_independent_gradients(self):
        trajectory_training.main()
