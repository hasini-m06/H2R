// Lint: catches real bugs (undefined names, unreachable code); formatting is left to the editor.
import js from '@eslint/js';
import globals from 'globals';

export default [
  { ignores: ['node_modules/', 'data/', 'web/assets/', 'tools/groot_export/.venv/'] },
  js.configs.recommended,
  {
    languageOptions: { ecmaVersion: 2023, sourceType: 'module', globals: { ...globals.browser, ...globals.node, THREE: 'readonly', CR: 'writable' } },
    rules: { 'no-unused-vars': ['warn', { args: 'none' }] },
  },
  { files: ['app/**/*.js', 'tools/**/*.js'], languageOptions: { sourceType: 'commonjs' } },
];
