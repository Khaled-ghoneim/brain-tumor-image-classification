# Dataset source record

## Collection-level source

The local `Dataset/` collection was identified by the project owner as coming
from [Brain tumor multimodal image (CT & MRI)](https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri).
The description supplied for this project says the images were collected from
multiple sources and modified.
This is collection-level attribution: the local files are not mapped to a
specific upstream source, dataset revision, or license.

The supplied description says the collection includes multiple patients and
images labeled with tumor type and location. The local copy currently exposes
`Healthy`/`Tumor` folder labels, candidate tumor subtype prefixes in some MRI
filenames, and no identified per-image location annotations, mask files,
patient IDs, or series IDs. Those description claims therefore remain
unverified for the local files. See the [data audit](planning/01_data_audit.md)
and [manifest](data_manifest.csv) for observed local contents.

## Upstream sources listed by the collection publisher

The following list was supplied with the project dataset. It records the
publisher's stated ingredients; it does not establish that every listed source
is represented in the local copy or identify which files came from where.

### CT

| Source | Link or note |
| --- | --- |
| CT Brain Segmentation Computer Vision Project | [Roboflow](https://universe.roboflow.com/joshua-zgc7b/ct-brain-segmentation) |
| CT and MRI brain scans | [Kaggle](https://www.kaggle.com/datasets/darren2020/ct-to-mri-cgan) |
| CT Head Scans (jpg files) | [Kaggle](https://www.kaggle.com/datasets/clarksaben/ct-head-scans) |
| Head CT Images for Classification | [Kaggle](https://www.kaggle.com/datasets/nipaanjum/head-ct-images-for-classification) |
| Anonymous brain | Private data; no public source link supplied |
| Unpaired MR-CT Brain Dataset for Unsupervised Image Translation | [Mendeley Data](https://data.mendeley.com/datasets/z4wc364g79/1) |

### MRI

| Source | Link |
| --- | --- |
| Brain Tumor (MRI Scans) | [Kaggle](https://www.kaggle.com/datasets/rm1000/brain-tumor-mri-scans) |
| Brain Tumor MRIs | [Kaggle](https://www.kaggle.com/datasets/vinayjayanti/brain-tumor-mris) |
| Siardataset | [Kaggle](https://www.kaggle.com/datasets/masoumehsiar/siardataset) |
| Brain tumors 256x256 | [Kaggle](https://www.kaggle.com/datasets/thomasdubail/brain-tumors-256x256) |
| Brain Tumor MRI Image Classification Dataset | [Kaggle](https://www.kaggle.com/datasets/iashiqul/brain-tumor-mri-image-classification-dataset) |
| Brain Tumor MRI (yes or no) | [Kaggle](https://www.kaggle.com/datasets/mohamada2274/brain-tumor-mri-yes-or-no) |
| BRAIN TUMOR CLASS CLASS Computer Vision Project | [Roboflow](https://universe.roboflow.com/college-sf5ih/brain-tumor-class-class) |
| Brain Tumor Detection Computer Vision Project | [Roboflow](https://universe.roboflow.com/tuan-nur-afrina-zahira/brain-tumor-detection-bmmqz) |
| Tumor Detection Computer Vision Project | [Roboflow](https://universe.roboflow.com/brain-tumor-detection-wsera/brain-tumor-detection-ko5jp) |

## Open provenance work

- Record the Kaggle dataset revision, publication/update date, and license.
- Check the terms for every upstream source, including redistribution and
  derivative-model terms; the private source needs explicit permission and
  provenance from its provider.
- Obtain a file-level source mapping, original label definitions, and any
  patient/series grouping information from the collection publisher if
  available.
- Verify that labels, tumor locations, and any masks are actually present and
  aligned in the local data before using them for a task that depends on those
  annotations.
