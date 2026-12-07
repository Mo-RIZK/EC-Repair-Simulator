import unittest
from system_builder import SystemBuilder

class NetworkTests(unittest.TestCase):
    def test_heterogeneous(self):
        config = dict(num_peers=6, chunks_per_shard=4, target_dup=.3,
                      total_mb=4, chunk_kb=256, file_count=2, size_variation=0,
                      seed=10, network=dict(upload_mbps=[80,800],
                      download_ratio=[1,2], pairwise_mbps=10000))
        state = SystemBuilder.from_config(config).build(2,1)
        for peer, upload in state.outgoing_bandwidths.items():
            self.assertLessEqual(upload, state.incoming_bandwidths[peer])
            self.assertLessEqual(state.incoming_bandwidths[peer], 2*upload)
        again = SystemBuilder.from_config(config).build(2,1)
        self.assertEqual(state.outgoing_bandwidths, again.outgoing_bandwidths)
        self.assertEqual(state.incoming_bandwidths, again.incoming_bandwidths)
        config["network"] = dict(upload_mbps=[2000,2000], download_ratio=[1,1], pairwise_mbps=2000)
        state = SystemBuilder.from_config(config).build(2,1)
        self.assertEqual(state.outgoing_bandwidths, state.incoming_bandwidths)
