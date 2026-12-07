
Este repositorio se creo como Proyecto Final de la materia de Aprendizaje Profundo y NAS para hacer un diagnóstico empírico de patologías del gradiente variando sistemáticamente la presencia de conexiones residuales, el tipo de función de activación (ReLU, LeakyReLU, GELU, SiLU) y la normalización (sin normalización, BatchNorm, LayerNorm). Se registra por capa convolucional la norma de los gradientes, el porcentaje de canales muertos y la sensibilidad a learning rate schedules (Warmup + Cosine Annealing vs. Step Decay) con distintos optimizadores (SGD con momentum vs. AdamW)

# Instalación

Clona o descarga el repositorio y entra en su directorio raíz.

```bash
git clone git@github.com:Daegas/CNN-TestBench.git
cd CNN-TestBench
```

(Recomendado) Crea un entorno virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Instala la biblioteca en modo editable:

```bash
python3 -m pip install -e .
```


# Environment Config
Copia el archivo `.env.example` y renombra la copia como `.env`:

```bash
cp .env-example .env
```

Abre el archivo `.env` y modifica la variable `DATA_DIR` para indicar la ubicación del directorio que contiene los datos.

Usa rutas absolutas:

```bash
PROJECT_DIR=/Users/usuario/Documents/project/
```

# APP

Banco de pruebas web (Shiny para Python) para explorar y comparar el entrenamiento
de arquitecturas CNN a partir de resultados **ya calculados**: pérdida, accuracy,
neuronas muertas, norma del gradiente y learning rate por época. La aplicación no
entrena: reproduce ("Play") los resultados guardados en disco.


![Dashboard](app/images/dashboard.png)
<!-- ![Selector de arquitectura](app/images/architecture_picker.jpeg) -->

## Funcionalidades

**Dashboard**
- Selección de una arquitectura conocida (solo las registradas en `known_archs.json`).
- Hiperparámetros del run (épocas, capas, semilla, learning rate, dataset) leídos de
  la configuración guardada, no editables.
- Botón **Play**: reproduce el entrenamiento época por época con las gráficas de
  pérdida y learning rate (escala logarítmica), neuronas muertas por capa y norma
  del gradiente por capa. Con la velocidad en 0 se muestra todo de una vez.
- Al reproducir, el bloque de hiperparámetros se sustituye por las métricas finales
  del run.

**Compare**
- Comparación de hasta 4 arquitecturas con un mismo `run_id` (por defecto `run_001`).
- Tipo de gráfica: pérdida, gradientes, neuronas muertas o learning rate.
- Cada fila muestra la arquitectura, la gráfica y el log de métricas del run.
- Ranking de los competidores con el criterio jerárquico: (1) mayor accuracy de
  validación, (2) menor fracción de canales muertos, (3) mayor estabilidad del
  gradiente (menor coeficiente de variación de su norma) y (4) menor pérdida de
  validación como desempate. Las tres primeras métricas usan una tolerancia de empate
  configurable (`CRITERIA` en `app/helpers/data_helpers.py`).
- Exportación a imagen (PNG): arquitectura, log, gráficas, arquitectura + gráficas,
  gráficas + log, o todo.

## Estructura del repositorio

```text
CNN-TestBench/
├── app/                  # aplicación Shiny
│   ├── app.py            # punto de entrada (navbar Dashboard / Compare)
│   ├── server.py         # conecta los controladores
│   ├── my_conf.py        # rutas y parámetros
│   ├── views/            # interfaz de cada pestaña
│   ├── controllers/      # lógica reactiva de cada pestaña
│   ├── helpers/          # lectura de datos y ranking
│   ├── styles/           # CSS
│   ├── utils/            # gráficas (grapher.py) y datos de ejemplo
│   └── images/           # capturas de este README
├── shared/data/          # datos que consume la aplicación (ver abajo)
├── code/                 # <descripción>
├── src/                  # <descripción>
├── reporte/              # <descripción>
└── pyproject.toml
```

## Requisitos

- Python 3.14 (versión con la que se desarrolló)
- Dependencias en `pyproject.toml` (Shiny para Python, shinywidgets, Plotly, pandas, numpy, …)

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .          # <ajusta si usas otro gestor>
```

## Ejecución

Desde la raíz del repositorio:

```bash
python3 -m shiny run --port 8000 --reload --autoreload-port 60282 app/app.py --host 0.0.0.0
```

- `--port`: puerto de la aplicación (ejemplo: `8000`). Abre `http://localhost:8000`.
- `--reload --autoreload-port 60282`: recarga automática al guardar cambios en el código.
- `--host 0.0.0.0`: permite entrar desde otros equipos de la red local
  (`http://<ip-de-tu-equipo>:8000`). La aplicación no tiene autenticación; para uso
  solo local, omite este parámetro.

## Datos

La aplicación lee de `shared/data/` (rutas definidas en `app/my_conf.py`):

```text
shared/data/
├── datasets_examples/              # imagen de cada dataset
├── jsons/
│   ├── registry.json               # arquitecturas, runs, configuración y métricas
│   ├── known_archs.json            # nombre visible -> id de arquitectura
│   └── known_blocks.json
└── model_results/
    └── <id_arquitectura>/
        ├── architecture.svg / .png
        ├── run_<run_id>_loss_history.csv
        ├── run_<run_id>_dead_history.csv
        ├── run_<run_id>_grad.csv
        └── run_<run_id>_lr_history.csv
```

- **`registry.json`**: por cada id de arquitectura, su imagen y una lista de `runs`.
  Cada run guarda su `config` (épocas, capas, semilla, learning rate, dataset, …),
  los archivos de resultados y sus `metrics` finales.
- **`known_archs.json`**: nombre visible de cada arquitectura y su id. El selector
  del Dashboard muestra solo estas.
- **CSV**: formato ancho, una fila por época; la primera columna es la época y el
  resto una columna por capa (capas + `stem`). El CSV de neuronas muertas guarda la
  **fracción** (0 a 1); la app la muestra como porcentaje (`DEAD_AS_PERCENT`).

### Generación de los datos

Los datos experimentales se generan mediante el script `code/commands/train.py`, que permite registrar arquitecturas y ejecutar sus entrenamientos. Cada arquitectura se define mediante bloques convolucionales configurables y se identifica con un ID único. Los resultados de cada ejecución se almacenan en `shared/data/model_results`, organizados por arquitectura.

El proceso consta de dos etapas:

**1. Registro de la arquitectura**

Se utiliza el comando `register` para definir la arquitectura, el número de canales por bloque, el optimizador y el scheduler.

Ejemplo:

```bash
python code/commands/train.py register \
  --blocks '2,T,L,B' '2,T,L,B' '2,T,L,B' '2,T,L,B' '2,T,L,B' \
          '2,T,L,B' '2,T,L,B' '2,T,L,B' '2,T,L,B' '2,T,L,B' \
  --block_channels 32 \
  --optimizer Step \
  --scheduler 'warmup+cosine'
```

El registro genera un identificador único para la arquitectura y guarda su representación gráfica (`architecture.svg`).

**2. Ejecución del entrenamiento**

Una vez registrada la arquitectura, se utiliza el comando `train`, indicando su ID y los parámetros del experimento.

Ejemplo:

```bash
python code/commands/train.py train \
  --arch ad3ec05fee \
  --seed 2026 \
  --batch_size 64 \
  --lr 0.01 \
  --epochs 5 \
  --samples 5000
```

El entrenamiento registra, por época, las métricas de pérdida y accuracy para entrenamiento y validación, así como el learning rate. También se calculan las normas de los gradientes y la proporción de canales muertos.

**Archivos generados**

Los resultados se guardan en una carpeta correspondiente al ID de cada arquitectura. Para cada ejecución se generan los siguientes archivos:

| Archivo | Contenido |
|---|---|
| `architecture.svg` | Diagrama de la arquitectura registrada. |
| `run_*_loss_history.csv` | Historial de pérdida y accuracy. |
| `run_*_grad.csv` | Normas de los gradientes por capa. |
| `run_*_dead_history.csv` | Historial de canales muertos. |
| `run_*_lr_history.csv` | Historial del learning rate. |

Cada nueva ejecución genera sus propios archivos, lo que permite conservar y comparar los resultados de distintas semillas y configuraciones.

