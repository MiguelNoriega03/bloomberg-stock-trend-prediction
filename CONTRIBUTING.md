# CONTRIBUTING.md

## CRÍTICO: NO Commitear Archivos Grandes

Este repositorio excluye archivos grandes de Git para mantener el repo liviano y rápido para todos los contribuidores.

### NUNCA Commitear Estos Archivos

```bash
# Checkpoints del modelo (~88 MB cada uno)
*.ckpt
*.pth
*.pt
*.h5

# Archivos de datasets (cientos de MB)
*.npy
*.npz
datasets/
crude-datasets/

# Logs y outputs
logs/
training_output.log
checkpoints/
```

### Cómo Compartir Modelos Entrenados

**Usar GitHub Releases en lugar de commits de Git:**

```bash
# 1. Preparar modelo para release
./scripts/prepare_release.sh

# 2. Subir a GitHub Releases
# Ir a: https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/new
# Subir el archivo .tar.gz generado (NO el .ckpt directamente)
```

### Antes de Crear un PR

**Revisar el tamaño de tu branch:**ranch:**

```bash
# Tu carpeta .git debería ser < 200 MB
du -sh .git

# Si es > 500 MB, commiteaste archivos grandes!
```

**Revisar qué archivos vas a commitear:**

```bash
# Ver archivos staged con tamaños
git ls-files -s | awk '{print $4}' | xargs ls -lh 2>/dev/null

# Asegúrate que NO aparezcan archivos .ckpt, .npy, o datasets!
```

### Solución: Commitee Archivos Grandes Accidentalmente

Si ya commiteaste archivos grandes:

```bash
# Opción 1: Deshacer último commit (si aún no hiciste push)
git reset --soft HEAD~1
git restore --staged <archivo-grande>

# Opción 2: Eliminar del historial (si ya hiciste push)
# ADVERTENCIA: Esto reescribe el historial!
git filter-branch --force --index-filter \
  "git rm --cached --ignore-unmatch path/to/large/file" \
  --prune-empty --tag-name-filter cat -- --all

# Force push (coordinar con el equipo primero!)
git push origin --force --all
```

### Flujo de Desarrollo

1. **Clonar repo (liviano - sin archivos grandes)**)**
   ```bash
   git clone https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction.git
   cd bloomberg-stock-trend-prediction
   ```

2. **Instalar dependencias**
   ```bash
   uv sync
   ```

3. **Descargar modelo pre-entrenado (si es necesario)**
   ```bash
   # Ver README.md para instrucciones de descarga
   # O descargar desde: https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases
   ```

4. **Trabajar en tu feature**
   ```bash
   git checkout -b tu-feature-branch
   # Hacer cambios...
   ```

5. **Antes de commitear - VERIFICAR QUE NO HAY ARCHIVOS GRANDES**RCHIVOS GRANDES**
   ```bash
   # Revisar qué vas a stagear
   git status
   
   # Asegurarse que estos están excluidos:
   git check-ignore datasets/ src/model/checkpoints/*.ckpt
   # Debería mostrar que están ignorados
   
   # Revisar tamaño de .git
   du -sh .git  # Debería ser ~178 MB
   ```

6. **Commitear SOLO cambios de código**
   ```bash
   git add src/  # Solo código
   git add README.md
   git commit -m "feat: descripción de tu feature"
   ```

7. **Push y crear PR**
   ```bash
   git push origin tu-feature-branch
   # Crear PR en GitHub
   ```

### Qué SÍ Puedes Commitear?

**Archivos de código:**
- `*.py` (Scripts de Python)
- `*.md` (Documentación)
- `*.toml`, `*.txt` (Archivos de configuración)
- `*.sh` (Scripts de shell)

**Muestras pequeñas de datos:**
- Fixtures de tests < 1 MB
- Outputs de ejemplo para documentación

**Configuración:**
- `.gitignore`, `.gitattributes`
- GitHub Actions workflows
- Editor configs

### Guías de Tamaño del Repositorio

| Tamaño | Estado | Acción |
|------|--------|--------|
| < 50 MB | Perfecto | Sigue así! |
| 50-200 MB | OK | Ten cuidado |
| 200-500 MB | Grande | Revisa qué está incluido |
| > 500 MB | Demasiado Grande | Elimina archivos grandes inmediatamente |

**Repo actual:** ~178 MB

### Preguntas?

Si no estás seguro si un archivo debe ser commiteado:

1. Revisa el tamaño: `ls -lh tu-archivo`
2. Si > 10 MB → **Usa GitHub Releases**
3. Si < 10 MB → Pregunta en PR/Slack

### Recursos

- [Documentación de GitHub Releases](https://docs.github.com/en/repositories/releasing-projects-on-github)
- [Guía de Git LFS](https://git-lfs.github.com/) (alternativa para archivos grandes)
- [Mejores prácticas de .gitignore](https://git-scm.com/docs/gitignore)

---

**Recuerda:** Repo liviano = Clones rápidos = Equipo feliz!
