# Security Policy

## Supported Versions

Security fixes are applied to the latest public release.

| Version | Supported |
|---|---|
| 1.x | Yes |
| < 1.0 | No |

## Reporting a Vulnerability

Please do not open a public issue for a suspected vulnerability. Contact the maintainers privately and include:

- A short description.
- Steps to reproduce.
- Potential impact.
- Suggested mitigation, if known.

## Threat Considerations

### Pickle Artifacts

This project loads scikit-learn artifacts with Python pickle. Pickle files can execute code when loaded. Only load artifacts produced by a trusted training run.

### User Uploads

MBOX files are untrusted input. Deployments should enforce upload size limits, isolate temporary files, and avoid logging private email content.

### CSV Export

Email text is sanitized to reduce spreadsheet formula injection risk when predictions are exported.

### Secrets

Do not store secrets, API keys, or private datasets in the repository.

## Safe Deployment Checklist

- Use trusted model artifacts.
- Run behind authentication for internal mail analysis.
- Limit upload size.
- Disable verbose error output for public deployments.
- Keep dependencies updated.
- Monitor logs without storing sensitive email contents.
