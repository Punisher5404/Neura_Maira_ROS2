# Large Files Manifest

Large-file audit threshold: files over 50 MB inside `/home/zaryab_khan/maira_ws`, excluding `.git`, virtualenvs, build, install, and log outputs.

| Size | Path | Purpose | Archive Decision |
| ---: | --- | --- | --- |
| 65.7 MB | `src/rg6_description.zip` | RG6 description archive/reference import | Include with Git LFS |
| 67.0 MB | `src/rg6_description/meshes/collision/RG6_Base.STL` | RG6 base collision mesh | Include with Git LFS |
| 67.0 MB | `src/rg6_description/meshes/visual/RG6_Base.STL` | RG6 base visual mesh | Include with Git LFS |

No non-virtualenv workspace file above 95 MB was found outside `.git`.

Previously committed history contains a large `.git/objects/pack` file and the old tracked virtualenv. The current archive commit removes the virtualenv from the index without deleting the original working-tree files. History was not rewritten.

