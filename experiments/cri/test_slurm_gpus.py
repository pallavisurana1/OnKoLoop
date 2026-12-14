import unittest
from unittest.mock import patch

from slurm_gpus import PartitionCapacity, choose_partition, parse_scontrol_nodes


class SlurmGpuSelectionTests(unittest.TestCase):
    def test_inventory_counts_free_gpus_on_mixed_nodes_and_excludes_down_nodes(self):
        capacities = parse_scontrol_nodes(
            "NodeName=node-a State=IDLE Partitions=gpuq* "
            "CfgTRES=cpu=64,mem=512000M,gres/gpu=4,gres/gpu:a100=4 "
            "AllocTRES=cpu=0,mem=0,gres/gpu=0,gres/gpu:a100=0 Gres=gpu:a100:4(S:0-3)\n"
            "NodeName=node-b State=MIXED Partitions=gpuq "
            "CfgTRES=cpu=64,mem=512000M,gres/gpu=4,gres/gpu:a100=4 "
            "AllocTRES=cpu=32,mem=100000M Gres=gpu:a100:4(S:0-3) "
            "GresUsed=gpu:a100:3(IDX:0-2)\n"
            "NodeName=node-c State=DOWN+DRAIN Partitions=gpuq "
            "CfgTRES=cpu=64,mem=512000M,gres/gpu=4,gres/gpu:a100=4 "
            "AllocTRES=cpu=0,mem=0,gres/gpu=0,gres/gpu:a100=0 Gres=gpu:a100:4(S:0-3)"
        )
        self.assertEqual(
            capacities,
            [
                PartitionCapacity(
                    name="gpuq",
                    gpu_total=12,
                    gpu_available=5,
                    idle_nodes=1,
                    available_nodes=2,
                    gpu_nodes=3,
                )
            ],
        )

    @patch("slurm_gpus._test_request", return_value=(True, "Job can start now"))
    def test_choose_uses_available_partition_and_checks_scheduler(self, test_request):
        capacities = [
            PartitionCapacity("gpuq", 8, 2, 1, 1, 4),
            PartitionCapacity("gpuq-large", 16, 8, 2, 2, 4),
        ]
        result = choose_partition(capacities, gpus=2, memory="48G", walltime="02:00:00")
        self.assertEqual(result, "gpuq-large")
        test_request.assert_called_once_with(
            "gpuq-large", 2, cpus=8, memory="48G", walltime="02:00:00"
        )

    @patch("slurm_gpus._test_request", return_value=(True, "accepted"))
    def test_allowlist_limits_candidate_partitions(self, _test_request):
        capacities = [
            PartitionCapacity("gpuq", 8, 8, 2, 2, 2),
            PartitionCapacity("gpuq-large", 16, 16, 2, 2, 2),
        ]
        result = choose_partition(capacities, gpus=1, allowed_partitions=["gpuq"])
        self.assertEqual(result, "gpuq")

    def test_no_available_gpu_request_fails_instead_of_guessing(self):
        capacities = [PartitionCapacity("gpuq", 8, 0, 0, 0, 2)]
        with self.assertRaisesRegex(RuntimeError, "No eligible partition"):
            choose_partition(capacities, gpus=1)


if __name__ == "__main__":
    unittest.main()
