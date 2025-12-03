## Descripción
<!-- Describe tus cambios en detalle -->

## Tipo de cambio
- [ ] Corrección de bug
- [ ] Nueva funcionalidad
- [ ] Actualización de documentación
- [ ] Refactorización
- [ ] Mejora de rendimiento

## Checklist

### IMPORTANTE - Archivos Grandes
- [ ] NO he commiteado archivos grandes (checkpoints, datasets, logs)
- [ ] Verifiqué que `.gitignore` excluye: `*.ckpt`, `*.npy`, `datasets/`, `checkpoints/`, `logs/`
- [ ] Si entrené un modelo, usé GitHub Releases para compartirlo (no Git)

### Calidad de Código
- [ ] Mi código sigue las guías de estilo del proyecto
- [ ] Realicé una auto-revisión de mi código
- [ ] Comenté mi código, particularmente en áreas difíciles de entender
- [ ] Mis cambios no generan nuevas advertencias

### Testing
- [ ] Probé mis cambios localmente
- [ ] Agregué tests que prueban que mi corrección es efectiva o que mi funcionalidad funciona

### Documentación
- [ ] Actualicé el README.md si fue necesario
- [ ] Actualicé el CHANGELOG.md si fue necesario

## Verificación de Tamaño del Branch

Ejecutar antes de crear PR:
```bash
# Verificar tamaño del branch
du -sh .git

# Debería ser < 200 MB
# Si es mayor, probablemente commiteaste archivos grandes por error
```

## Capturas de pantalla (si aplica)
<!-- Agregar capturas de pantalla aquí -->

## Notas Adicionales
<!-- Cualquier información adicional -->

---

**Recordar:** 
- Nunca hacer commit: `*.ckpt`, `*.npy`, `datasets/`, `logs/`
- Compartir modelos vía: [GitHub Releases](https://github.com/MiguelNoriega03/bloomberg-stock-trend-prediction/releases)
- Usar script: `./scripts/prepare_release.sh` para preparar releases de modelos
