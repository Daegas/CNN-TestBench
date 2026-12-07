
# Instalación

Clona o descarga el repositorio y entra en su directorio raíz.

```bash
git clone git@github.com:Daegas/datos_semisinteticos.git
cd datos_semisinteticos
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
