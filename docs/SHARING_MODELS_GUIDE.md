# 🎯 Cómo Compartir el Modelo Entrenado

## Paso 1: Preparar el Modelo para GitHub Release

```bash
# Ejecuta el script que creé
./scripts/prepare_release.sh
```

**Esto generará:**
- ✅ `release/best-model-v2.0.tar.gz` (~30 MB comprimido)
- ✅ `release/RELEASE_NOTES.md` (descripción completa)
- ✅ SHA256 checksum para verificación

## Paso 2: Crear GitHub Release

1. Ve a: https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/new

2. **Tag version:** `v2.0`

3. **Release title:** `Pre-trained Model v2.0 (85.67% accuracy)`

4. **Description:** Copia el contenido de `release/RELEASE_NOTES.md`

5. **Attach files:** Arrastra `release/best-model-v2.0.tar.gz`

6. Click **"Publish release"**

## Paso 3: Tu Compañero Descarga el Modelo

```bash
# Tu compañero clona el repo (ligero, sin modelos)
git clone https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction.git
cd bloomberg-stock-trend-prediction

# Instala dependencias
uv sync

# Descarga el modelo desde GitHub Releases
curl -L -o model.tar.gz \
  https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases/download/v2.0/best-model-v2.0.tar.gz

# Extrae
tar -xzf model.tar.gz -C src/model/checkpoints/
rm model.tar.gz

# ¡Listo para usar!
python -c "from src.model.utils import load_model; print('✅ Modelo cargado!')"
```

---

## ✅ Ventajas de Este Enfoque

| Antes | Ahora |
|-------|-------|
| ❌ Branch de 500+ MB | ✅ Repo de ~178 MB |
| ❌ Clones lentos | ✅ Clones rápidos |
| ❌ Git history pesado | ✅ History limpio |
| ❌ Compañeros molestos | ✅ Compañeros felices |
| ❌ Problemas de push/pull | ✅ Push/pull instantáneos |

---

## 🚫 Reglas Importantes

### NUNCA hacer:
```bash
# ❌ NO HACER ESTO
git add src/model/checkpoints/*.ckpt
git add datasets/
git add *.npy
```

### SÍ hacer:
```bash
# ✅ HACER ESTO
git add src/  # Solo código .py
git add README.md
git add scripts/

# Y para compartir modelos:
./scripts/prepare_release.sh
# Luego subir a GitHub Releases
```

---

## 📊 Verificación Antes de Push

```bash
# Siempre verifica el tamaño antes de push
du -sh .git

# Debería ser:
# ✅ < 200 MB  → Perfecto
# ⚠️ 200-500 MB → Revisar
# 🔴 > 500 MB  → ¡PROBLEMA! Borraste algo grande

# Ver qué archivos están en staging
git status

# Asegúrate que NO aparezcan:
# - *.ckpt
# - *.npy
# - datasets/
# - checkpoints/
```

---

## 🆘 Si Tu Compañero Ya Subió Archivos Grandes

```bash
# Si el branch ya tiene archivos grandes en el historial
# Y no se ha mergeado a main:

# 1. Crear nuevo branch limpio desde main
git checkout main
git pull
git checkout -b miguel-clean-v2

# 2. Cherry-pick solo los commits de código (sin los grandes)
git cherry-pick <commit-hash-del-codigo>

# 3. Push del branch limpio
git push origin miguel-clean-v2

# 4. Borrar el branch pesado
git push origin --delete miguel-branch-pesado
```

---

## 💡 Tips para el Equipo

1. **Antes de cada commit:**
   ```bash
   git status  # Ver qué vas a commitear
   du -sh .git  # Verificar tamaño del repo
   ```

2. **Usa el PR template automático:**
   - Cuando crees un PR, verás un checklist automático
   - Marca todas las casillas antes de hacer merge

3. **Modelo actualizado = Nueva release:**
   - Entrenaste el modelo? → GitHub Release
   - NO hagas git add checkpoint.ckpt

4. **Comunica con el equipo:**
   - "Subí modelo v2.1 a Releases"
   - "Actualicen con: `./scripts/download_model.sh v2.1`"

---

## 📞 Preguntas Frecuentes

**P: ¿Puedo commitear CSVs pequeños?**
R: Si son < 1 MB y son ejemplos/tests, sí. Pero datasets completos NO.

**P: ¿Qué pasa con los notebooks (.ipynb)?**
R: Están en .gitignore. Si necesitas compartir uno, hazlo en un gist.

**P: ¿Git LFS no sería mejor?**
R: GitHub Releases es gratis e ilimitado. Git LFS tiene límites de 1GB/mes.

**P: ¿Cómo sé si mi branch es muy pesado?**
R: `du -sh .git` > 500 MB = Problema. > 1 GB = Crisis.

---

**Recuerda: Código en Git, Modelos en Releases! 🚀**
