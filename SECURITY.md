# Security and operational boundaries

Keep device credentials, private measurement logs and account tokens outside Git.
Report suspected secrets or vulnerabilities privately to a repository maintainer;
use GitHub private vulnerability reporting when available. Do not place credentials
in an issue or pull request. Rotate any exposed token before investigating history.

Only load trusted Joblib/model artifacts. Checksums identify expected files; pickle
loading is not safe for an untrusted model supplied by an unknown author.

Firmware examples are educational. Review the specific sketch's startup and motor
control behavior before upload. Sensor/condition displays do not constitute a validated
protection interlock, medical device or industrial maintenance decision system.
