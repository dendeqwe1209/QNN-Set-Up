"""Bộ đếm tùy chọn. Chỉ bật trong lượt profiling riêng."""
from collections import Counter
from fractions import Fraction

# Cột cố định để xuất CSV; 0 = có đo và bằng 0, None = không áp dụng.
FIELDS = (
    "bound_terms", "bound_minmax", "forward_relu_checks", "forward_unstable",
    "margin_affine_terms", "backward_calls", "backward_layers",
    "backward_weight_terms", "backward_relu_terms", "backsub_calls",
    "backsub_node_visits", "backsub_nonzero_nodes", "backsub_coeff_terms",
    "symbolic_relu_checks", "symbolic_unstable", "hull_calls", "hull_candidates",
    "hull_max_vertices", "projection_steps", "affine_form_terms",
    "region_relu_checks", "split_events", "clip_calls", "clip_intersections",
    "vertex_evaluations", "peak_regions", "final_regions", "final_vertices",
    "max_numerator_bits", "max_denominator_bits",
)


class Metrics:
    def __init__(self):
        self.values = Counter()

    def add(self, key, count=1):
        self.values[key] += count

    def maximum(self, key, value):
        self.values[key] = max(self.values[key], value)

    def observe(self, *items):
        """Độ dài bit của giá trị hữu tỉ quan sát được tại các điểm đo."""
        for item in items:
            if isinstance(item, Fraction):
                self.maximum("max_numerator_bits", abs(item.numerator).bit_length())
                self.maximum("max_denominator_bits", item.denominator.bit_length())
            elif isinstance(item, dict):
                self.observe(*item.values())
            elif isinstance(item, (tuple, list)):
                self.observe(*item)

    def snapshot(self):
        return {key: self.values.get(key) for key in FIELDS}
