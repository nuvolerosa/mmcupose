# Flag sets for MmMeshPredictorTF (must match mmmesh_LSTM/SRNN.py if-conditions).
# rnn=True → x3 temporal backbone; rnn=False → 1-layer (*_1tb).
# att directly describes whether GlobalPointNet uses attention.

def cases(case):
    supported   = (
        "BGAF_wa", "BGF_wa", "GF_wa", "GF_woa", "BGF_woa",
        "GF_woa_1tb", "BGF_woa_1tb",
    )
    if case not in supported:
        raise ValueError(f"Unknown model-design case: {case!r}; expected one of {supported}")
    ablation_case   = {
        "base": False,
        "global": False,
        "anchor": False,
        "fusion": False,
        "att": False,
        "rnn": False,
    }
    if case == "BGAF_wa":
        # BGAF_wa lstmx3
        ablation_case["base"]   = True
        ablation_case["global"] = True
        ablation_case["anchor"] = True
        ablation_case["fusion"] = True
        ablation_case["att"]    = True
        ablation_case["rnn"]    = True
    if case == "BGF_wa":
        # BGF_wa lstmx3
        ablation_case["base"]   = True
        ablation_case["global"] = True
        ablation_case["anchor"] = False
        ablation_case["fusion"] = True
        ablation_case["att"]    = True
        ablation_case["rnn"]    = True
    if case == "GF_wa":
        # GF_wa lstmx3
        ablation_case["base"]   = False
        ablation_case["global"] = True
        ablation_case["anchor"] = False
        ablation_case["fusion"] = True
        ablation_case["att"]    = True
        ablation_case["rnn"]    = True
    if case == "GF_woa":
        # GF_woa lstmx3
        ablation_case["base"]   = False
        ablation_case["global"] = True
        ablation_case["anchor"] = False
        ablation_case["fusion"] = True
        ablation_case["att"]    = False
        ablation_case["rnn"]    = True
    if case == "BGF_woa":
        # BGF_woa lstmx3
        ablation_case["base"]   = True
        ablation_case["global"] = True
        ablation_case["anchor"] = False
        ablation_case["fusion"] = True
        ablation_case["att"]    = False
        ablation_case["rnn"]    = True
    if case == "BGF_woa_1tb":
        # BGF_woa lstmx1
        ablation_case["base"]   = True
        ablation_case["global"] = True
        ablation_case["anchor"] = False
        ablation_case["fusion"] = True
        ablation_case["att"]    = False
        ablation_case["rnn"]    = False
    if case == "GF_woa_1tb":
        # GF_woa lstmx1
        ablation_case["base"]   = False
        ablation_case["global"] = True
        ablation_case["anchor"] = False
        ablation_case["fusion"] = True
        ablation_case["att"]    = False
        ablation_case["rnn"]    = False
    return ablation_case
