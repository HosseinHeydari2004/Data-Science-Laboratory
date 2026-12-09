"""Build offline notebooks from the same ML implementation used by the worker."""

import io
import json
import zipfile
from pathlib import Path

import nbformat as nb

from . import services, store


def source_cells():
    root = Path(__file__).parent
    data_source = (root / "data.py").read_text()
    clean_code = data_source[data_source.index("def clean(") : data_source.index("def parse_upload(")]
    model_code = (root / "ml.py").read_text().replace("from .data import ROW, clean", "")
    return [
        nb.v4.new_code_cell("import numpy as np\nimport pandas as pd\nROW = '__sample_id'\n\n" + clean_code),
        nb.v4.new_code_cell(model_code),
    ]


def notebook(identifiers):
    runs = [services.completed(identifier, details=False) for identifier in identifiers]
    packages = runs[0]["dependencies"]
    install = " ".join(f"{key}=={value}" for key, value in packages.items()) + " matplotlib"
    cells = [
        nb.v4.new_markdown_cell(
            "# ML Lablator experiment reproduction\n\n"
            "Install the captured environment in an isolated kernel using `pip install " + install + "`. "
            "Keep exported Parquet files alongside this notebook. The files include immutable sample identifiers. "
            "All preprocessing is fitted within each training fold."
        ),
        *source_cells(),
        nb.v4.new_code_cell(
            "from pathlib import Path\nimport hashlib\nimport json\nimport joblib\n"
            "import matplotlib.pyplot as plt\n\n"
            "def run(config, expected_fingerprint):\n"
            "    path = Path(config['version'] + '.parquet')\n"
            "    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_fingerprint\n"
            "    frame = pd.read_parquet(path)\n"
            "    result, pipeline = train(frame, config, lambda stage, *_: print(stage))\n"
            "    return result, pipeline, frame"
        ),
    ]
    for index, item in enumerate(runs):
        cells += [
            nb.v4.new_markdown_cell(
                f"## {item['name']}\n\nRun ID: `{item['id']}`. The following cell rebuilds splits, preprocessing and the model."
            ),
            nb.v4.new_code_cell(
                f"config = json.loads({json.dumps(item['config'])!r})\n"
                f"result_{index}, pipeline, frame = run(config, {item['dataset_fingerprint']!r})\n"
                f"result = result_{index}\n"
                "print(result['metrics'])\nprint(result['cross_validation'])\n"
                f"joblib.dump(pipeline, 'pipeline-{index}.joblib')\n"
                "if 'embedding' in result:\n"
                "    points = np.array([row['coordinates'] for row in result['embedding']])\n"
                "    plt.scatter(points[:, 0], points[:, 1], c=[row['cluster'] for row in result['embedding']])\n"
                "elif 'confusion' in result:\n"
                "    metrics.ConfusionMatrixDisplay(np.array(result['confusion']), display_labels=result['classes']).plot()\n"
                "else:\n"
                "    rows = pd.DataFrame(result['samples'])\n"
                "    plt.scatter(rows['actual'], rows['predicted'])\n"
                "if hasattr(pipeline, 'predict'):\n"
                "    display(predict(pipeline, frame.head(5), result['feature_schema'], result['labels']))"
            ),
        ]
    if len(runs) == 2:
        cells.append(
            nb.v4.new_code_cell(
                "assert result_0['split_fingerprint'] == result_1['split_fingerprint']\n"
                "display(pd.DataFrame([result_0['metrics'], result_1['metrics']], index=['Baseline', 'Variant']).T)"
            )
        )
    document = nb.v4.new_notebook(
        cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    )
    nb.validate(document)
    return nb.writes(document).encode()


def bundle(identifiers):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("experiment.ipynb", notebook(identifiers))
        for version in {services.completed(run, details=False)["config"]["version"] for run in identifiers}:
            archive.write(store.artifact(version, "parquet"), f"{version}.parquet")
    return stream.getvalue()
