// SPDX-License-Identifier: Apache-2.0
// Centralized application metadata sourced from package.json (zero scattered brand strings)

import pkg from '../../package.json';
import logoSvg from '../../assets/logo.svg?raw';
import logoLightSvg from '../../assets/logo-light.svg?raw';

export const APP_META = {
  title: pkg.displayName,
  subtitle: pkg.description,
  packageName: pkg.name,
  repoUrl: pkg.homepage,
  license: pkg.license,
  logoSvg,
  logoLightSvg,
} as const;
