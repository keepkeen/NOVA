# External dependencies and comparisons

Core computation uses PyTorch, NumPy, SciPy, and scikit-learn. Point-cloud file
loading additionally uses Open3D. Some historical preparation helpers optionally
use PyTorch Geometric / torch-cluster. Install their CUDA-specific wheels only
when needed, following upstream instructions; they are not NOVA model layers.

Dataset files and third-party detector code/weights are **not bundled**.
Obtain Real3D-AD and Anomaly-ShapeNet from their official releases and observe
the respective terms. Existing aligned inputs / FPS sidecars are additional
experiment assets, not replacement official dataset releases.

| Comparison | Official upstream | Scope |
|---|---|---|
| PO3AD | https://github.com/yjnanan/PO3AD | Separate detector and generator comparisons |
| CASL | https://github.com/zyh16143998882/CASL | Separate detector and generator comparisons |
| PA3AD | https://github.com/NingxiaoJian/PA3AD | Paper-formula synthesis adaptation excludes hole |
| R3D-AD | https://github.com/zhouzheyuan/r3d-ad | Separate detector comparison |
| AF3AD | https://github.com/vpc-ccg/AF3AD | Generator comparison, not a separate detector |


Their native dependencies, licenses and training contracts are distinct. This
snapshot does not claim to package complete baseline reproductions. Generator
transfer and detector transfer are two different experiments; neither is an
unmodified reproduction of the complete published pipeline.

ASN raw registration additionally requires the Python bindings from
[TEASER++](https://github.com/MIT-SPARK/TEASER-plusplus). This external native
dependency is not vendored, and its upstream license/notices must be retained
when separately redistributing a build. See docs/ASN_ALIGNMENT.md.
