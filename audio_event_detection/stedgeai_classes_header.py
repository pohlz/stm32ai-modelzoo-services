"""Package the frozen training class mapping without loading TensorFlow.

Called by stedgeai_compile.ps1 using the python executable on PATH (PyYAML
required). Only <experiment>/.hydra/config.yaml supplies class metadata.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_classes(experiment, model, model_name):
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("Class header generation requires PyYAML in the python environment on PATH; install with python -m pip install PyYAML.") from exc

    source = Path(experiment).resolve() / ".hydra" / "config.yaml"
    if not source.is_file():
        raise ValueError(f"Missing saved training configuration: {source}. Restore this experiment's original .hydra/config.yaml; class names cannot be inferred from output scores.")

    class UniqueLoader(yaml.SafeLoader):
        pass

    def unique_mapping(loader, node):
        loader.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=True)
            if key in result:
                raise ValueError(f"Duplicate configuration key: {key!r}")
            result[key] = loader.construct_object(value_node, deep=True)
        return result

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)
    source_bytes = source.read_bytes()
    try:
        config = yaml.load(source_bytes.decode("utf-8-sig"), Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid saved YAML configuration: {source}: {exc}") from exc
    dataset = config.get("dataset") if isinstance(config, dict) else None
    if not isinstance(dataset, dict):
        raise ValueError("Saved training configuration must contain a dataset mapping.")
    labels = dataset.get("class_names")
    if not isinstance(labels, list) or not labels:
        raise ValueError("Saved dataset.class_names must contain the training labels. External label files, inferred classes and unresolved interpolations are not recoverable safely; restore the actual class list in this experiment's saved metadata.")
    for label in labels:
        if not isinstance(label, str) or not label.strip() or "\0" in label or "${" in label or label == "???":
            raise ValueError(f"Invalid or unresolved class name: {label!r}")
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate class names in saved dataset.class_names.")
    garbage = dataset.get("use_garbage_class", False)
    multi_label = dataset.get("multi_label", False)
    if not isinstance(garbage, bool) or not isinstance(multi_label, bool):
        raise ValueError("dataset.use_garbage_class and dataset.multi_label must be resolved booleans.")
    if multi_label:
        raise ValueError("Only single-label classification is supported by this class header workflow.")
    preprocessing = config.get("preprocessing", {})
    if garbage and isinstance(preprocessing, dict) and preprocessing.get("gsc_default") is True:
        raise ValueError("GSC training uses explicit silence/unknown classes and forbids use_garbage_class.")
    if garbage:
        if "other" in labels:
            raise ValueError("use_garbage_class adds 'other'; it must not also appear in class_names.")
        labels = labels + ["other"]
    labels = sorted(labels)
    model = Path(model).resolve(strict=True)
    return {
        "schema_version": 1,
        "model_name": model_name,
        "model": str(model),
        "model_sha256": sha256(model),
        "source": str(source),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "class_number": len(labels),
        "class_list": labels,
        "ordering": "Python sorted() Unicode code-point order, matching training",
        "use_garbage_class": garbage,
        "string_encoding": "UTF-8 source without BOM; readable Unicode labels with C syntax/control characters escaped",
        "validated": False,
    }


def atomic_write(path, text):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def c_string(text):
    # Octal escapes have a fixed maximum of three digits, unlike C hex escapes.
    # Escape '?' too so label text cannot introduce C trigraphs.
    # Keep printable Unicode readable in the UTF-8 header. Only C syntax and
    # control characters need escaping; preserve their original UTF-8 bytes.
    return '"' + "".join(character if character.isprintable() and character not in ('"', '?', '\\')
                         else "".join(f"\\{byte:03o}" for byte in character.encode("utf-8"))
                         for character in text) + '"'


def generate_header(manifest_path, generated, model, model_name):
    manifest_path = Path(manifest_path)
    metadata = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    current = inspect_classes(Path(metadata["source"]).parent.parent, model, model_name)
    for key in current:
        if key != "validated" and current[key] != metadata.get(key):
            raise ValueError(f"Training metadata or model changed after preflight ({key}); rerun compilation.")
    generated = Path(generated)
    stai_header = generated / f"stai_{model_name}.h"
    stai = stai_header.read_text(encoding="utf-8-sig")
    prefix = "STAI_" + model_name.upper()

    def macro(suffix):
        matches = re.findall(r"^\s*#define\s+" + re.escape(prefix + suffix) + r"\s+([^\r\n]+)", stai, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous {prefix + suffix} in {stai_header}.")
        return matches[0].strip()

    def integer_macro(suffix):
        value = macro(suffix)
        match = re.fullmatch(r"\(?\s*(\d+)[uUlL]*\s*\)?", value)
        if not match:
            raise ValueError(f"Unsupported integer definition for {prefix + suffix}: {value}")
        return int(match.group(1))

    if integer_macro("_OUT_NUM") != 1:
        raise ValueError("Expected one classification output tensor.")
    if macro("_OUT_1_FORMAT").strip("() ") != "STAI_FORMAT_FLOAT32":
        raise ValueError("Expected a FLOAT32 classification output tensor.")
    count = integer_macro("_OUT_1_SIZE")
    if count != metadata["class_number"]:
        raise ValueError(f"Class count mismatch: saved training metadata has {metadata['class_number']} labels, but {prefix}_OUT_1_SIZE is {count}. No class header generated.")
    if integer_macro("_OUT_1_SIZE_BYTES") != count * 4:
        raise ValueError("Classification output byte size does not match FLOAT32 scores.")
    macro_prefix = model_name.upper() + "_AUDIO"
    guard = macro_prefix + "_CLASSES_H"
    source_comment = json.dumps(metadata["source"], ensure_ascii=False).replace("*/", "* /")
    indexed = "\n".join(f" * {i}: {json.dumps(label, ensure_ascii=False).replace('*/', '* /')}" for i, label in enumerate(metadata["class_list"]))
    header = f"""/* Generated model class metadata. Keep with the matching compiled model.
 * Model: {model_name}
 * Training config: {source_comment}
 * Config SHA-256: {metadata['source_sha256']}
 * Model SHA-256: {metadata['model_sha256']}
 * Order: {metadata['ordering']}
 * Saved as UTF-8 without BOM; compile source and string literals as UTF-8.
 * Labels below use zero-based output indices; strings contain UTF-8 bytes.
{indexed}
 */
#ifndef {guard}
#define {guard}

#define {macro_prefix}_CLASS_NUMBER {count}U
#define {macro_prefix}_CLASS_LIST \\
    {{{','.join(c_string(label) for label in metadata['class_list'])}}}

#endif /* {guard} */
"""
    target = generated / f"{model_name}_audio_classes.h"
    atomic_write(target, header)
    metadata.update(validated=True, header=target.name, header_sha256=sha256(target),
                    stai_header_sha256=sha256(stai_header), output_class_number=count)
    atomic_write(manifest_path, json.dumps(metadata, ensure_ascii=True, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--experiment", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--manifest", required=True)
    generate.add_argument("--generated", required=True)
    for command in (inspect, generate):
        command.add_argument("--model", required=True)
        command.add_argument("--model-name", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.model_name):
        parser.error("model-name must be a lowercase C identifier starting with a letter")
    try:
        if args.action == "inspect":
            metadata = inspect_classes(args.experiment, args.model, args.model_name)
        else:
            metadata = generate_header(args.manifest, args.generated, args.model, args.model_name)
        print(json.dumps(metadata, ensure_ascii=True))
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"Class metadata error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
