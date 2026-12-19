<!-- SYNTHETIC TEST FIXTURE -->
# Redirect Test Cheat Sheet

## Introduction

Open redirects help a [phishing](https://example.org/phishing) attacker <b>reuse</b> a trusted domain.

## Safe Redirects

Validate the destination against an allowlist.

```php
<?php header("Location: /home"); ?>
```

### Example

Use `a < b` comparisons carefully.

## Dangerous Redirects

Never redirect to user input.
