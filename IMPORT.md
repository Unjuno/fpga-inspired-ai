# Original experiment archive import

The `experiments/stage01` through `experiments/stage14` directories contain the original archived files, separated by stage. Original ZIP integrity was checked and every extracted file is hashed in `archive_manifest.json`. This is not an independent rerun of all experiments. Keep each stage in its own working directory: legacy scripts use local imports and in some cases require checkpoints from earlier stages (see their READMEs). Some scripts contain original absolute container paths; adapt paths to your checkout before running. Raw data, timing logs and checkpoints have been retained. No new license is assigned by this import. Third-party packages and their corpora remain subject to their upstream licenses.

To add the original records to the public repository using your authenticated Git client:

```sh
git clone https://github.com/Unjuno/fpga-inspired-ai.git
# From the unpacked publication bundle, copy experiments/ and archive_manifest.json into that clone.
cd fpga-inspired-ai
git add experiments archive_manifest.json
git commit -m 'Import complete original FPGA-AI experimental archives'
git push origin main
```

Read the per-stage READMEs before loading checkpoints or running scripts. Checkpoints should be loaded with PyTorch weights_only=True wherever compatible. The imported archives do not constitute a production software package or evidence of a large LLM capability.
