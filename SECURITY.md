# Security policy

## Reporting
Report a vulnerability privately through GitHub: **Security → Report a vulnerability** on this repository
(https://github.com/tharunpista/code-red-vortex/security/advisories/new). Do not open a public issue.
Expect a first answer within 7 days.

## Scope
- The Studio desktop app (`studio/app/`): it runs with `contextIsolation`, `sandbox` and no `nodeIntegration`, serves pages over a private
  `app://` scheme, and exposes only the dataset-export calls through `preload.js`.
- The installers and launchers (`install.*`, `codered.*`) and the setup scripts in `isaac/`.
- Videos and webcam frames are processed locally and never uploaded.

## Supported versions
Only the latest release receives fixes.
