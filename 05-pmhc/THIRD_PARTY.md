# Third-party tools

Not vendored here. Commits below were read from the local clones used in the campaign (remote URL and HEAD).

| Tool | Source | Commit |
|---|---|---|
| uplifting-biomolecular-modeling (tool kit: BoltzGen, Boltz-2, RFdiffusion3, RF3, ProteinMPNN, ColabDesign, ...) | https://github.com/anthropics/uplifting-biomolecular-modeling | `f4f62fa` |
| IPSAE | https://github.com/DunbrackLab/IPSAE | `6174cf9` |
| binder-prescreen (Adaptyv) | https://github.com/adaptyvbio/binder-prescreen | `c9dcab0` |

Versions named in the scripts and data manifests: BoltzGen 0.3.2, Boltz-2 2.2.1 (MSAs via the ColabFold server, `boltz.data.msa.mmseqs2`),
RFdiffusion3 + ProteinMPNN, RoseTTAFold3, AlphaFold2. Sources: BoltzGen https://github.com/HannesStark/boltzgen, Boltz-2 https://github.com/jwohlwend/boltz, RFdiffusion3 / RoseTTAFold3 / ProteinMPNN in Foundry https://github.com/RosettaCommons/foundry, ColabDesign https://github.com/sokrypton/ColabDesign.

Structures 7OW3, 7OW4, 7OW5, 7OW6 come from the RCSB PDB (checksums in `data/raw/structures_sha256.txt`);
UniProt P01116, P13746, P61769, Q5S3G3 sequences are in `data/raw/uniprot/`.
