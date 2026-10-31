import unittest

import pandas as pd

from scripts.summarize_unified_study import maintained_accounts


class MaintainedArtifactsTests(unittest.TestCase):
    def test_public_filter_keeps_original_b_values_without_old_search_policies(self):
        data = pd.DataFrame([
            {'market': 'sp500', 'policy': 'original', 'net_return': .0123456789},
            {'market': 'sp500', 'policy': 'market_state', 'net_return': -.0234567891},
            {'market': 'sp500', 'policy': 'residual_typed_gp', 'net_return': 9.},
        ])
        result = maintained_accounts(data)
        pd.testing.assert_frame_equal(result, data.iloc[:2])

    def test_public_filter_requires_b_for_each_market(self):
        data = pd.DataFrame([
            {'market': 'sp500', 'policy': 'original'},
            {'market': 'sp500', 'policy': 'market_state'},
            {'market': 'csi300', 'policy': 'original'},
        ])
        with self.assertRaisesRegex(ValueError, 'csi300'):
            maintained_accounts(data)

    def test_public_filter_does_not_silently_drop_a_market_with_only_retired_policies(self):
        data = pd.DataFrame([
            {'market': 'sp500', 'policy': 'original'},
            {'market': 'sp500', 'policy': 'market_state'},
            {'market': 'csi300', 'policy': 'residual_typed_gp'},
        ])
        with self.assertRaisesRegex(ValueError, 'csi300'):
            maintained_accounts(data)


if __name__ == '__main__':
    unittest.main()
