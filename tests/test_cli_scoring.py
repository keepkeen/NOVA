import sys

import numpy as np
import pytest

from nova.cli import main


def test_score_cli_requires_only_head_response(tmp_path, monkeypatch):
    points = 32
    source = tmp_path / "input.npz"
    output = tmp_path / "scores.npz"
    np.savez(
        source,
        evidence_tail=np.zeros(points, np.float32),
        local_index=np.stack([(np.arange(16) + i) % points for i in range(points)]),
    )
    monkeypatch.setattr(
        sys, "argv", ["nova", "score", "--input", str(source), "--output", str(output)]
    )
    main()
    with np.load(output) as result:
        assert result["score_output"].item() == "scoring"
        assert np.allclose(result["point"], np.log(2))
        assert result["object"] == result["point"].max()
    with pytest.raises(SystemExit):
        main()
