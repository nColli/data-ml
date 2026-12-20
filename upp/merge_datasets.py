import argparse
import shutil
from pathlib import Path

DATASET_PATHS = [
    "../datasets/upp/PIID_Turkey",
    "../datasets/upp/PU_Iran"
]
OUTPUT_PATH = "../datasets/upp/merge_dataset"
CLASSES = ["1", "2", "3", "4"]


def get_classes(dataset: Path, classes: list[str] | None) -> list[str]:
    subcarpetas = sorted(d.name for d in dataset.iterdir() if d.is_dir())
    return subcarpetas


def merge_datasets(
    dataset_paths: list[str | Path] | None = None, 
    output_path: str | Path | None = None, 
    classes: list[str] | None = None
) -> None:
    dataset_paths = dataset_paths if dataset_paths is not None else DATASET_PATHS #se sobreescribe si cuando se importa cambia (para notebook)
    output_path = Path(output_path if output_path is not None else OUTPUT_PATH)
    classes = classes if classes is not None else CLASSES

    if output_path.exists():
        #print(f"La carpeta {output_path} ya existe, merge completado. Elimine carpeta para continuar...")
        #return
        shutil.rmtree(output_path)
        print(f"Se elimino la carpeta {output_path}")

    output_path.mkdir(parents=True)

    for dataset in dataset_paths:
        dataset = Path(dataset)

        if not dataset.is_dir():
            print(f"No existe {dataset}")
            continue

        nombre_dataset = dataset.resolve().name
        
        print(f"Merge {nombre_dataset}")

        subcarpetas = get_classes(dataset, classes)

        for clase in subcarpetas:
            origen = dataset / clase

            if not origen.is_dir():
                print(f"{dataset} no tiene clase {clase}")
                return

            destino = output_path / clase
            destino.mkdir(parents=True, exist_ok=True) #solo crea si existe - solo creo en primer dataset que mergeo

            copiados = 0
            for archivo in origen.rglob("*"):
                if not archivo.is_file():
                    continue

                archivo_destino = destino / f"{nombre_dataset}_{archivo.name}"

                shutil.copy2(archivo, archivo_destino)
                copiados += 1

            print(f"Dataset {nombre_dataset}, clase {clase} copiadas {copiados} imagenes")

    



if __name__ == "__main__":
    merge_datasets()