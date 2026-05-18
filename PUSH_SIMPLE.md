# 🚀 Cómo Hacer Push - Método Simple (HTTPS)

## Solución más sencilla: Usar HTTPS con Token Personal

### Paso 1: Cambiar a HTTPS (ya listo ✅)
```bash
git remote set-url origin https://github.com/CCMarv/Diasgnostico-pred.git
```

### Paso 2: Generar Token Personal de GitHub

1. **Ir a GitHub:**
   - Ve a: https://github.com/settings/tokens

2. **Crear nuevo token:**
   - Click: "Generate new token" → "Generate new token (classic)"
   - Nota: "Token para proyecto Diagnostico-pred"
   - Expiración: "90 days" o "No expiration"
   - Scopes: Selecciona **solo** `repo` (control total sobre repos privados)

3. **Copiar el token:**
   - IMPORTANTE: Copia el token generado (empieza con `ghp_...`)
   - Solo se muestra UNA vez, guárdalo en lugar seguro

### Paso 3: Hacer Push

```bash
git push -u origin pipeline-optimizado-v2
```

Cuando te pida autenticación:
- **Username:** Tu usuario de GitHub (CCMarv)
- **Password:** EL TOKEN GENERADO (no tu contraseña de GitHub)

### Ejemplo:

```bash
$ git push -u origin pipeline-optimizado-v2
Username for 'https://github.com': CCMarv
Password:
# ↑ Pega aquí el token (ghp_...) NO tu contraseña
```

### ✅ Verificar que Funcionó

```bash
# Verificar branches remotas
git branch -r

# Debería mostrar:
# origin/pipeline-optimizado-v2
```

---

## ⚠️ ¿Por qué Token y No Contraseña?

GitHub **ya no acepta contraseñas** para operaciones Git desde 2021. Debes usar:
- Token personal (recomendado para uso personal)
- SSH keys (recomendado para uso frecuente)

---

## 🎯 Método Alternativo: SSH (Más complejo pero más conveniente a largo plazo)

Si prefieres SSH y configurarlo correctamente:

```bash
# 1. Generar llave SSH específica para GitHub
ssh-keygen -t ed25519 -C "tu_email@ejemplo.com" -f ~/.ssh/github_ed25519

# 2. Iniciar ssh-agent
eval "$(ssh-agent -s)"

# 3. Agregar llave al agent
ssh-add ~/.ssh/github_ed25519

# 4. Copiar llave pública
cat ~/.ssh/github_ed25519.pub

# 5. Ir a GitHub: Settings → SSH and GPG keys → New SSH key
#    Pegar el contenido de github_ed25519.pub

# 6. Cambiar URL a SSH
git remote set-url origin git@github.com:CCMarv/Diasgnostico-pred.git

# 7. Push
git push -u origin pipeline-optimizado-v2
```

---

**Recomendación:** Usa el método de HTTPS con token personal por ahora, es más rápido y simple.

Estado actual: ✅ URL cambiada a HTTPS, listo para push con token
