# ------------------------------------------------------------------------------
# Custom-Mode VPC, Private Google Access, Direct VPC Egress & Firewall Rules
# ------------------------------------------------------------------------------
# Routes all outbound Cloud Run traffic through a dedicated custom-mode VPC
# subnet with Private Google Access (`private.googleapis.com` VIPs), Cloud NAT
# (for HTTPS IAP JWKS fetches from www.gstatic.com), and zero-trust ingress/
# egress firewall rules.

resource "google_compute_network" "sec_edgar_vpc" {
  count = var.enable_vpc_egress ? 1 : 0

  project                 = var.project_id
  name                    = var.vpc_network_name
  auto_create_subnetworks = false
  routing_mode            = "REGIONAL"
  description             = "Custom-mode VPC for SEC EDGAR Analyst Cloud Run Direct VPC Egress and Private Google Access."

  depends_on = [google_project_service.required_apis]
}

resource "google_compute_subnetwork" "cloud_run_egress" {
  count = var.enable_vpc_egress ? 1 : 0

  project                  = var.project_id
  name                     = "${var.vpc_network_name}-cloud-run-${var.region}"
  region                   = var.region
  network                  = google_compute_network.sec_edgar_vpc[0].id
  ip_cidr_range            = var.vpc_subnet_cidr
  private_ip_google_access = true
  description              = "Private Google Access subnet for Cloud Run Direct VPC Egress."

  log_config {
    aggregation_interval = "INTERVAL_5_SEC"
    flow_sampling        = 0.5
    metadata             = "INCLUDE_ALL_METADATA"
  }
}

# ------------------------------------------------------------------------------
# Private DNS Zone for Google APIs (private.googleapis.com -> 199.36.153.8/30)
# ------------------------------------------------------------------------------
resource "google_dns_managed_zone" "private_googleapis" {
  count = var.enable_vpc_egress ? 1 : 0

  project     = var.project_id
  name        = "${var.vpc_network_name}-private-googleapis"
  dns_name    = "googleapis.com."
  description = "Private DNS zone routing *.googleapis.com to Private Google Access VIPs."
  visibility  = "private"

  private_visibility_config {
    networks {
      network_url = google_compute_network.sec_edgar_vpc[0].id
    }
  }

  depends_on = [google_project_service.required_apis]
}

resource "google_dns_record_set" "private_googleapis_a" {
  count = var.enable_vpc_egress ? 1 : 0

  project      = var.project_id
  managed_zone = google_dns_managed_zone.private_googleapis[0].name
  name         = "private.googleapis.com."
  type         = "A"
  ttl          = 300
  rrdatas      = ["199.36.153.8", "199.36.153.9", "199.36.153.10", "199.36.153.11"]
}

resource "google_dns_record_set" "private_googleapis_cname" {
  count = var.enable_vpc_egress ? 1 : 0

  project      = var.project_id
  managed_zone = google_dns_managed_zone.private_googleapis[0].name
  name         = "*.googleapis.com."
  type         = "CNAME"
  ttl          = 300
  rrdatas      = ["private.googleapis.com."]
}

# ------------------------------------------------------------------------------
# Regional Endpoints DNS Forwarding Zone (*.rep.googleapis.com)
# ------------------------------------------------------------------------------
# Private Google Access VIPs (199.36.153.8/30) do not serve regional endpoint
# (*.rep.googleapis.com) TLS certificates (e.g. modelarmor.<region>.rep.googleapis.com).
# A more-specific private forwarding zone overrides the *.googleapis.com wildcard
# so regional endpoints resolve to their genuine Google regional IPs.
resource "google_dns_managed_zone" "rep_googleapis_forwarding" {
  count = var.enable_vpc_egress ? 1 : 0

  project     = var.project_id
  name        = "${var.vpc_network_name}-rep-googleapis-forwarding"
  dns_name    = "rep.googleapis.com."
  description = "Forward *.rep.googleapis.com regional endpoints (e.g., Model Armor) to public DNS."
  visibility  = "private"

  private_visibility_config {
    networks {
      network_url = google_compute_network.sec_edgar_vpc[0].id
    }
  }

  forwarding_config {
    target_name_servers {
      ipv4_address    = "8.8.8.8"
      forwarding_path = "default"
    }
    target_name_servers {
      ipv4_address    = "8.8.4.4"
      forwarding_path = "default"
    }
  }

  depends_on = [google_project_service.required_apis]
}

# ------------------------------------------------------------------------------
# Regional Cloud Router & Cloud NAT (HTTPS egress for IAP JWKS on www.gstatic.com)
# ------------------------------------------------------------------------------
resource "google_compute_router" "egress_router" {
  count = var.enable_vpc_egress ? 1 : 0

  project     = var.project_id
  name        = "${var.vpc_network_name}-router-${var.region}"
  region      = var.region
  network     = google_compute_network.sec_edgar_vpc[0].id
  description = "Cloud Router backing Cloud NAT for outbound HTTPS JWKS fetches."
}

resource "google_compute_router_nat" "egress_nat" {
  count = var.enable_vpc_egress ? 1 : 0

  project                            = var.project_id
  name                               = "${var.vpc_network_name}-nat-${var.region}"
  router                             = google_compute_router.egress_router[0].name
  region                             = var.region
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "LIST_OF_SUBNETWORKS"

  subnetwork {
    name                    = google_compute_subnetwork.cloud_run_egress[0].id
    source_ip_ranges_to_nat = ["ALL_IP_RANGES"]
  }

  log_config {
    enable = true
    filter = "ERRORS_ONLY"
  }
}

# ------------------------------------------------------------------------------
# Zero-Trust VPC Firewall Rules (Default Deny Ingress/Egress + HTTPS Allowlist)
# ------------------------------------------------------------------------------
resource "google_compute_firewall" "deny_all_ingress" {
  count = var.enable_vpc_egress ? 1 : 0

  project       = var.project_id
  name          = "${var.vpc_network_name}-deny-all-ingress"
  network       = google_compute_network.sec_edgar_vpc[0].name
  direction     = "INGRESS"
  priority      = 65534
  source_ranges = ["0.0.0.0/0"]
  description   = "Zero-trust default deny for all inbound VPC traffic."

  deny {
    protocol = "all"
  }

  log_config {
    metadata = "INCLUDE_ALL_METADATA"
  }
}

resource "google_compute_firewall" "allow_egress_private_google_apis" {
  count = var.enable_vpc_egress ? 1 : 0

  project            = var.project_id
  name               = "${var.vpc_network_name}-allow-egress-private-google-apis"
  network            = google_compute_network.sec_edgar_vpc[0].name
  direction          = "EGRESS"
  priority           = 1000
  destination_ranges = ["199.36.153.8/30"]
  description        = "Allow HTTPS (443) egress to Private Google Access VIPs (private.googleapis.com)."

  allow {
    protocol = "tcp"
    ports    = ["443"]
  }
}

resource "google_compute_firewall" "allow_egress_https" {
  count = var.enable_vpc_egress ? 1 : 0

  project            = var.project_id
  name               = "${var.vpc_network_name}-allow-egress-https"
  network            = google_compute_network.sec_edgar_vpc[0].name
  direction          = "EGRESS"
  priority           = 1100
  destination_ranges = ["0.0.0.0/0"]
  description        = "Allow HTTPS (443) egress via Cloud NAT for Google IAP JWKS (www.gstatic.com) and OIDC certs."

  allow {
    protocol = "tcp"
    ports    = ["443"]
  }
}

resource "google_compute_firewall" "deny_all_egress" {
  count = var.enable_vpc_egress ? 1 : 0

  project            = var.project_id
  name               = "${var.vpc_network_name}-deny-all-egress"
  network            = google_compute_network.sec_edgar_vpc[0].name
  direction          = "EGRESS"
  priority           = 65534
  destination_ranges = ["0.0.0.0/0"]
  description        = "Zero-trust default deny for all non-HTTPS outbound VPC traffic (blocks HTTP, SSH, arbitrary TCP/UDP)."

  deny {
    protocol = "all"
  }

  log_config {
    metadata = "INCLUDE_ALL_METADATA"
  }
}
