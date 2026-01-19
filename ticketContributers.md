Subject: To identify the top drivers of last month's 5,300 CI/CD tickets and determine this month-to-date count (through 01/20/2026) and the top drivers

Hi team,

We received 5,300 CI/CD-related tickets last month. This working session has two objectives:

Objective 1: Assign 100% of last month's 5,300 tickets (December 2025) to the correct owner bucket so we can quantify volume by team and identify the top drivers per bucket.

Objective 2: Determine how many CI/CD-related tickets were created this month-to-date (through 01/20/2026), assign them to the same buckets, and identify the top drivers per bucket.

================================================================================
TICKET OWNERSHIP TREE
================================================================================

Tickets
├─ Platform (Ops + SMEs)
│   ├─ GitHub Enterprise
│   ├─ GitHub SaaS
│   ├─ GitHub Actions Runner Platform (OCP Platform: ARC/runners/controllers)
│   ├─ Jenkins Platform
│   ├─ CIWAT-SCP API Platform (OCP Platform: Kubernetes runtime)
│   ├─ JFrog Artifactory
│   └─ CD Platform (UCD, Harness)
│
├─ Product (Breakfix Ops + SMEs)
│   ├─ EPL
│   │   ├─ Checkout
│   │   ├─ Build
│   │   ├─ Test
│   │   ├─ Publish
│   │   ├─ SCM Tag
│   │   ├─ GTG (Good To Go)
│   │   └─ Scan (Sonar, BlackDuck, Checkmarx, Other)
│   │
│   ├─ EPL-X
│   │   ├─ Checkout
│   │   ├─ Build
│   │   ├─ Test
│   │   ├─ Publish
│   │   ├─ SCM Tag
│   │   ├─ GTG (Good To Go)
│   │   └─ Scan (Sonar, BlackDuck, Checkmarx, Other)
│   │
│   ├─ CIWAT-SCP API
│   └─ CD Product (UCD, Harness)
│
├─ App Team
│   └─ Repo/Build Tools/Code/Config
│
└─ Other
    └─ New / unclassified issue type

================================================================================
LABEL ASSIGNMENT (36 labels)
================================================================================

Instructions: Assign ONE label per ticket based on root cause/ownership.

--------------------------------------------------------------------------------
Platform Labels (7)
--------------------------------------------------------------------------------
platform-github-enterprise
platform-github-saas
platform-github-actions-runners
platform-jenkins
platform-ciwat-scp-api-platform
platform-jfrog-artifactory
platform-cd-platform

--------------------------------------------------------------------------------
Product Labels (27)
--------------------------------------------------------------------------------

EPL Pipeline (10):
product-epl-checkout
product-epl-build
product-epl-test
product-epl-publish
product-epl-scm-tag
product-epl-gtg
product-epl-scan-sonar
product-epl-scan-blackduck
product-epl-scan-checkmarx
product-epl-scan-other

EPL-X Pipeline (10):
product-epl-x-checkout
product-epl-x-build
product-epl-x-test
product-epl-x-publish
product-epl-x-scm-tag
product-epl-x-gtg
product-epl-x-scan-sonar
product-epl-x-scan-blackduck
product-epl-x-scan-checkmarx
product-epl-x-scan-other

Other Product (2):
product-ciwat-scp-api
product-cd-product

--------------------------------------------------------------------------------
App Team Labels (1)
--------------------------------------------------------------------------------
app-team-repo-build-tools-code-config

--------------------------------------------------------------------------------
Other Labels (1)
--------------------------------------------------------------------------------
other-unclassified

================================================================================
DELIVERABLES
================================================================================

1. Ticket assignment: All tickets labeled with one of the 36 labels above
2. Volume report: Count by main bucket (Platform, Product, App Team, Other) and sub-category
3. Top drivers: Top 3-5 issues per bucket with ticket counts
4. Trend comparison: December 2025 vs January 2026 Month-To-Date (through 01/20)

================================================================================

Please come prepared with access to the ticketing system for live labeling during the session.

Thanks,
[Your Name]
