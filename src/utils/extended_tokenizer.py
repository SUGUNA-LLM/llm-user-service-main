import logging
import os
import re
from datetime import datetime, timezone
from typing import List, Dict, Any

logger = logging.getLogger("fintax")

__all__ = ["ExtendedTokenizer", "get_extended_tokenizer"]

GST_DOMAIN_TOKENS: List[str] = [
    # Original Tokens
    "GST", "GSTIN", "ITC", "CGST", "SGST", "IGST",
    "TDS", "TCS", "Section_80C", "Section_194C",
    "GST_return", "GST_registration", "Section_16",
    "Section_22", "ITR", "HRA", "Form_16","gst",
    
    # ========================================================================
    # GST CORE TYPES & COMPONENTS
    # ========================================================================
    "GSTR", "GST_rate", "tax_rate", "tax_slab",
    "UGST", "compensation_cess", "integrated_tax", "central_tax", 
    "state_tax", "union_tax", "GST_compensation", "GST_cess",
    
    # GST FORMS & RETURNS
    "GSTR_1", "GSTR_2", "GSTR_2A", "GSTR_2B", "GSTR_3", "GSTR_3B",
    "GSTR_4", "GSTR_5", "GSTR_5A", "GSTR_6", "GSTR_7", "GSTR_8",
    "GSTR_9", "GSTR_9A", "GSTR_10", "GSTR_11",
    "outward_supply", "inward_supply", "amended_return", "revised_return",
    "nil_return", "GST_reconciliation", "HSN_summary", "SAC_summary",
    
    # GST REGISTRATION & RELATED
    "GST_registration", "GSTIN_application", "registration_certificate",
    "temporary_registration", "provisional_registration",
    "ARN", "acknowledgement_reference_number", "registration_approval",
    "registration_cancellation", "voluntary_cancellation",
    "deregistration", "inactive_registration", "suspended_registration",
    "threshold_limit", "exemption_threshold", "turnover_limit",
    
    # ITC - INPUT TAX CREDIT
    "input_tax_credit", "credit_claim", "available_credit",
    "blocked_credit", "ineligible_credit", "credit_utilization",
    "credit_reversal", "credit_restriction", "credit_amendment",
    "ITC_reconciliation", "ITC_recapture", "ITC_transition",
    "ITC_section_17", "ITC_section_17_1", "ITC_section_17_5",
    "eligible_supply", "blocked_supply", "exempt_supply",
    
    # GST SECTIONS
    "Section_2", "Section_4", "Section_5", "Section_8", "Section_9",
    "Section_10", "Section_11", "Section_12", "Section_13",
    "Section_15", "Section_17", "Section_18",
    "Section_20", "Section_23", "Section_24",
    "Section_25", "Section_28", "Section_29", "Section_30",
    "Section_31", "Section_32", "Section_33", "Section_34",
    "Section_35", "Section_36", "Section_37", "Section_38",
    "Section_39", "Section_40", "Section_41", "Section_42",
    "Section_44", "Section_49", "Section_51", "Section_52",
    "Section_54", "Section_139", "Section_142", "Section_143",
    
    # GST PROCEDURES & PROCESSES
    "place_of_supply", "time_of_supply", "value_of_supply",
    "reverse_charge", "supply_chain", "credit_chain",
    "inter_state_supply", "intra_state_supply", "supply_to_consumer",
    "supply_of_goods", "supply_of_services", "composite_supply",
    "mixed_supply", "free_supply", "export_supply",
    "zero_rated_supply", "deemed_supply", "e_commerce",
    
    # GST COMPLIANCE & DOCUMENTATION
    "compliance_certificate", "compliance_report", "audit_report",
    "GST_audit", "statutory_audit", "internal_audit",
    "tax_audit", "field_audit", "desk_audit",
    "record_maintenance", "invoice_maintenance", "document_retention",
    "retention_period", "audit_trail", "transaction_log",
    "GST_ledger", "mismatch_report",
    
    # GST PENALTIES & PROSECUTIONS
    "penalty", "interest", "late_fee", "surcharge",
    "penalty_section_122", "penalty_section_122A", "penalty_section_122B",
    "penalty_section_123", "penalty_section_125", "penalty_section_129",
    "penalty_section_130", "penalty_wrongful_refund",
    "prosecution", "cognizable_offense", "non_cognizable_offense",
    "wrongful_ITC_claim", "false_invoice", "tax_evasion",
    "suppression_income", "furnishing_false_documents",
    
    # GST EXEMPTIONS & SPECIAL SCHEMES
    "exempt_supply", "exemption", "notification_exemption",
    "exemption_limit", "composition_scheme",
    "annual_scheme", "quarterly_scheme", "composition_percentage",
    "composition_CGST", "composition_SGST", "composition_IGST",
    "scheme_eligibility", "scheme_benefits",
    "turnover_based_scheme", "business_turnover_limit",
    
    # GST REFUND RELATED
    "refund", "refund_claim", "refund_application", "refund_voucher",
    "RFD_01", "excess_credit", "zero_rated_refund",
    "export_refund", "deemed_export_refund", "refund_order",
    "refund_amount", "refund_interest", "refund_processing",
    
    # GST E-COMMERCE & TECHNOLOGY
    "e_commerce", "e_commerce_operator", "electronic_commerce",
    "online_marketplace", "marketplace_seller", "FDI_norms",
    "inventory_model", "marketplace_model", "fulfillment_partner",
    "cash_on_delivery", "e_invoicing", "electronic_invoice",
    "e_way_bill", "electronic_waybill", "invoice_registration",
    "invoice_validity", "QR_code", "digital_signature",
    "digital_authentication", "GST_portal", "GSTN", "GST_network",
    
    # GST LEGAL & APPEALS
    "advance_ruling", "AAR_advance_authority_ruling",
    "tax_appeal", "first_appeal", "second_appeal", "revision",
    "revisional_petition", "writ_petition", "civil_appeal",
    "competent_authority", "appellate_authority", "judicial_authority",
    "GST_council", "council_notification", "council_decision",
    
    # GST VALUATION
    "valuation_rules", "transaction_value", "open_market_value",
    "comparable_uncontrolled_price", "cost_plus", "cost_insurance_freight",
    "FOB", "CIF", "assessable_value", "taxable_value",
    
    # GST STATE SPECIFIC
    "SGST", "state_goods_and_services_tax",
    "state_jurisdiction", "state_authority", "state_commissioner",
    "state_tax_officer", "state_GST_department", "UT_tax", "union_territory_tax",
    
    # ========================================================================
    # INCOME TAX FORMS
    # ========================================================================
    "ITR_1", "ITR_2", "ITR_3", "ITR_4", "ITR_5", "ITR_6", "ITR_7",
    "Form_16A", "Form_49AA", "Form_49AAA",
    "Form_15G", "Form_15H", "Form_10F",
    "Form_61", "Form_64", "Form_AIS", "Form_26AS",
    "Form_NSDL", "Form_TDS", "Form_TCS",
    
    # INCOME TAX DEDUCTION SECTIONS
    "Section_80CCC", "Section_80CCD", "Section_80CCE",
    "Section_80D", "Section_80DD", "Section_80DDB", "Section_80E",
    "Section_80EE", "Section_80EEA", "Section_80EEB", "Section_80EEC",
    "Section_80G", "Section_80GG", "Section_80GGA", "Section_80GGC",
    "Section_80IA", "Section_80IAB", "Section_80IAC",
    "Section_80IB", "Section_80IC", "Section_80ID", "Section_80IE",
    "Section_80JJA", "Section_80JJAA", "Section_80JJAA_startup",
    "Section_87A", "Section_89", "Section_92BA",
    "Section_10", "Section_10_A", "Section_10_AA",
    
    # INCOME TAX DEDUCTIONS & ALLOWANCES
    "house_rent_allowance", "standard_deduction",
    "life_insurance", "PPF", "public_provident_fund",
    "NSC", "national_savings_certificate", "ELSS", "equity_linked_savings",
    "tuition_fee", "medical_insurance", "health_insurance",
    "donation", "charity", "contribution",
    "interest_home_loan", "principal_home_loan", "stamp_duty",
    "registration_charges", "home_loan_interest",
    
    # ========================================================================
    # TDS - TAX DEDUCTED AT SOURCE
    # ========================================================================
    "tax_deducted_at_source", "TDS_rate", "TDS_section",
    "Section_192", "Section_193", "Section_194", "Section_194A",
    "Section_194B", "Section_194C", "Section_194D", "Section_194E",
    "Section_194F", "Section_194G", "Section_194H", "Section_194I",
    "Section_194J", "Section_194K", "Section_194LA", "Section_194LB",
    "Section_194LC", "Section_194LD", "Section_195", "Section_196",
    "Section_197", "Section_199", "TDS_certificate", "Form_16",
    "TDS_payment", "TDS_filing", "TDS_challan", "ITNS_281",
    "TDS_deductee", "TDS_deductor", "TDS_compliance",
    "TDS_return_filing", "quarterly_TDS", "annual_TDS",
    
    # TCS - TAX COLLECTED AT SOURCE
    "tax_collected_at_source", "TCS_rate", "TCS_section",
    "Section_206C", "Section_206C_1", "Section_206C_1H",
    "Section_206CC", "TCS_certificate", "TCS_payment",
    "TCS_filing", "TCS_challan", "TCS_collector",
    
    # ========================================================================
    # ROC - REGISTRAR OF COMPANIES
    # ========================================================================
    "ROC", "registrar_of_companies", "company_registration",
    "CIN", "corporate_identification_number",
    "company_name", "registered_office", "principal_place_of_business",
    "MCA", "ministry_of_corporate_affairs",
    
    # ROC FILINGS & FORMS
    "ROC_filing", "ROC_return", "ROC_form",
    "Form_INC_1", "Form_INC_2", "Form_INC_3", "Form_INC_4",
    "Form_INC_5", "Form_INC_6", "Form_INC_7", "Form_INC_8",
    "Form_INC_9", "Form_INC_10", "Form_SPP", "Form_CSR",
    "Form_DIR_12", "Form_MR_1", "Form_MR_2", "Form_MGT_7",
    "Form_MGT_8", "Form_MGT_9", "Form_AOC_1", "Form_AOC_2",
    "Form_AOC_3", "Form_AOC_4", "Form_DPT_1", "Form_XBRL",
    "Form_20B", "Form_SPP_1", "Form_SPP_2",
    
    # ROC COMPANY TYPES & CLASSES
    "private_company", "public_company", "one_person_company",
    "OPC", "small_company", "startup_company",
    "producer_company", "foreign_company", "LLP",
    "limited_liability_partnership", "partnership_firm",
    
    # ROC COMPLIANCE & GOVERNANCE
    "board_of_directors", "director_identification_number",
    "DIN", "company_director", "managing_director", "CFO",
    "chief_financial_officer", "company_secretary", "CS",
    "annual_general_meeting", "AGM", "extraordinary_general_meeting",
    "EGM", "board_meeting", "committee_meeting",
    "audit_committee", "risk_committee", "nomination_committee",
    "remuneration_committee", "stakeholder_committee",
    
    # ROC FILINGS & DEADLINES
    "annual_return", "financial_statements", "balance_sheet",
    "profit_loss_statement", "cash_flow_statement", "audit_report",
    "board_report", "director_report", "statutory_auditor",
    "internal_auditor", "chartered_accountant", "CA",
    "auditor_report", "auditor_certificate",
    
    # ROC CAPITAL & SHARE MANAGEMENT
    "share_capital", "authorized_capital", "issued_capital",
    "paid_up_capital", "share_certificate", "stock_exchange",
    "BSE", "NSE", "share_allotment", "share_transfer",
    "share_buyback", "share_split", "share_consolidation",
    "preference_shares", "equity_shares", "dividend",
    "dividend_declaration", "dividend_payment",
    
    # ROC CORPORATE ACTIONS
    "merger", "amalgamation", "demerger", "acquisition",
    "takeover", "scheme_of_arrangement", "scheme_of_merger",
    "corporate_restructuring", "name_change",
    "registered_office_change", "change_of_articles",
    "change_of_memorandum", "conversion_to_OPC",
    
    # ROC REGULATORY COMPLIANCE
    "corporate_governance", "code_of_conduct", "code_of_ethics",
    "whistle_blower_policy", "insider_trading_policy",
    "related_party_transactions", "RPT", "transfer_pricing",
    "TP_documentation", "TP_study", "material_subsidiary",
    "independent_director", "promoter", "promoter_group",
    
    # ROC STATUTORY REQUIREMENTS
    "statutory_compliance", "regulatory_compliance",
    "MCA_compliance", "Companies_Act", "Companies_Act_2013",
    "CA_2013", "Secretarial_Standards", "SS",
    "ICSI", "company_law_board", "NCLT",
    "national_company_law_tribunal", "NCLAT",
    
    # ROC COMPLIANCE OFFICER
    "compliance_officer", "data_protection_officer",
    "DPO", "grievance_redressal_mechanism",
    "complaint_handling", "investigation_process",
    "corrective_action", "preventive_action",
    
    # ========================================================================
    # TAX TERMINOLOGY - GENERAL & MISCELLANEOUS
    # ========================================================================
    "tax_resident", "tax_non_resident", "indian_tax_resident",
    "financial_year", "FY", "assessment_year", "AY",
    "tax_year", "previous_year", "current_year",
    "provisional_assessment", "best_judgment_assessment",
    "reassessment", "return_processing", "return_filing",
    "tax_paid", "tax_payable", "tax_liability", "tax_credit",
    "tax_relief", "tax_exemption", "tax_holiday",
    "tax_amnesty", "voluntary_disclosure_scheme", "VDS",
    
    # ACCOUNTING & FINANCIAL TERMS
    "accounting_standard", "AS", "IND_AS", "indian_accounting_standard",
    "IFRS", "international_financial_reporting_standard",
    "ledger", "journal", "voucher", "invoice", "bill",
    "receipt", "payment", "expense", "revenue", "income",
    "asset", "liability", "equity", "capital", "reserve",
    "provision", "depreciation", "amortization", "impairment",
    
    # COMPLIANCE TERMS
    "compliance", "regulatory", "statutory", "mandatory",
    "documentation", "record_keeping", "archival",
    "retention_requirement", "inspection", "scrutiny",
    "assessment", "verification", "validation",
    
    # ADDITIONAL ENGLISH TERMS FOR COMPLETENESS
    "tax_return", "tax_computation", "tax_assessment",
    "tax_notice", "tax_demand", "tax_credit_note",
    "tax_adjustment", "tax_reconciliation",
    "tax_planning", "tax_optimization", "tax_avoidance",
    "tax_evasion_prevention", "anti_tax_evasion",
    "compliance_certification", "compliance_attestation",
    "quarterly_return", "monthly_return", "annual_return",
    "provisional_credit", "final_credit", "excess_credit",
    "blocked_input_credit", "ineligible_input",
    "eligible_input", "creditable_input",
    
    # PROCEDURAL TERMS
    "filing_deadline", "due_date", "grace_period",
    "extension_of_time", "late_filing", "delayed_filing",
    "timely_filing", "filing_status", "filing_requirement",
    "filing_frequency", "filing_mode", "offline_filing",
    "online_filing", "portal_filing", "system_filing",
    
    # FINANCIAL TERMS
    "cash_flow", "working_capital", "liquidity",
    "solvency", "profitability", "efficiency",
    "valuation", "fair_value", "book_value",
    "market_value", "intrinsic_value", "replacement_value",
    
    # LEGAL TERMS
    "legal_compliance", "regulatory_framework", "legal_requirement",
    "legal_notice", "legal_opinion", "legal_interpretation",
    "statutory_provision", "statutory_requirement",
    "legal_dispute", "litigation", "resolution",
    "arbitration", "mediation", "settlement",
    
    # MANAGEMENT TERMS
    "management_responsibility", "management_representation",
    "management_override", "management_assessment",
    "management_judgment", "management_control",
    "internal_control", "control_environment",
    "control_objective", "control_activity", "monitoring",
    
    # AUDIT TERMS
    "audit_plan", "audit_scope", "audit_objective",
    "audit_procedure", "audit_testing", "audit_sample",
    "audit_finding", "audit_observation", "audit_recommendation",
    "audit_evidence", "audit_documentation", "working_paper",
    "audit_conclusion", "audit_opinion", "audit_qualification",
    "going_concern", "material_weakness", "significant_deficiency",
    
    # REPORTING TERMS
    "financial_reporting", "regulatory_reporting",
    "management_reporting", "exception_reporting",
    "variance_reporting", "dashboard_reporting",
    "report_format", "report_structure", "report_template",
    "report_timeliness", "report_accuracy", "report_completeness",
]

class ExtendedTokenizer:

    def __init__(self) -> None:
        # NOTE: We intentionally avoid HuggingFace downloads at runtime.
        # Token counting for Mistral API calls uses a lightweight offline tokenizer fallback.
        # If you *explicitly* want HF tokenizers (local only), set USE_HF_TOKENIZER=true.
        self.tokenizer = None
        self.model_name: str = ""
        self.backend: str = "offline"

        try:
            from src.shared.config import settings

            model_name = getattr(settings, "TOKENIZER_MODEL", "") or ""
            self.model_name = model_name
            use_hf = str(os.getenv("USE_HF_TOKENIZER", "")).strip().lower() in ("1", "true", "yes", "on")

            if use_hf:
                # Local-only HF tokenizer (no network). This keeps existing feature optional.
                from transformers import AutoTokenizer  # type: ignore

                logger.info(f"[Tokenizer] Loading (local HF): {model_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
                self.backend = "hf_local"
                try:
                    added = self.tokenizer.add_tokens(GST_DOMAIN_TOKENS)
                    logger.info(f"[Tokenizer] Added {added} custom tokens")
                except Exception:
                    # Non-fatal; some tokenizers are immutable.
                    pass
            else:
                # Default: offline fallback (no HF / no network).
                self.backend = "offline"
                if model_name:
                    logger.info(f"[Tokenizer] Loading (offline): {model_name}")
                else:
                    logger.info("[Tokenizer] Loading (offline): <default>")

        except Exception as exc:
            # Never crash app on tokenizer init.
            logger.warning(f"[Tokenizer] INIT fallback: {exc}", exc_info=True)
            self.tokenizer = None
            self.backend = "offline"

    # ------------------------------------------------------------------

    def _simple_tokenize(self, text: str) -> List[str]:
        """
        Offline tokenization approximation:
        - keeps Unicode words
        - keeps punctuation as separate tokens
        """
        if not text:
            return []
        # \w is Unicode-aware in Python; this works for Tamil/Devanagari too.
        return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)

    def get_token_details(self, text: str) -> Dict[str, Any]:

        # ✅ Input validation
        if not text or not isinstance(text, str):
            logger.error(f"[Tokenizer] Invalid input: {text}")
            return {"text": str(text), "tokens": [], "count": 0}

        try:
            tokenization_start = datetime.now(timezone.utc).isoformat(timespec="seconds")
            model_display = self.model_name or "<default>"
            backend_display = self.backend or ("hf_local" if self.tokenizer is not None else "offline")

            if self.tokenizer is not None:
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                tokens = self.tokenizer.convert_ids_to_tokens(ids)
                clean_tokens = [t for t in tokens if t and t.strip() and t != "▁"]
            else:
                clean_tokens = [t for t in self._simple_tokenize(text) if t and t.strip()]

            result = {
                "text": text,
                "tokens": clean_tokens,
                "count": len(clean_tokens),
            }

            # 🔥 EXACT TERMINAL OUTPUT (your required format)
            print("\n==============================", flush=True)
            print(f"Tokenizer Start (UTC): {tokenization_start}", flush=True)
            print(f"Tokenizer Model: {model_display} ({backend_display})", flush=True)
            print(f"Question: {text}", flush=True)
            print(f"Token Count: {result['count']}", flush=True)
            print(f"Tokens: {result['tokens']}", flush=True)
            print("==============================\n", flush=True)

            # also log (production)
            logger.info(f"[TOKENS] count={result['count']}")

            return result

        except Exception as exc:
            logger.error(f"[Tokenizer] ERROR: {exc}", exc_info=True)
            print(f"❌ TOKENIZER ERROR: {exc}", flush=True)

            return {"text": text, "tokens": [], "count": 0}


# ------------------------------------------------------------------

_instance = None


def get_extended_tokenizer() -> ExtendedTokenizer:
    global _instance
    if _instance is None:
        _instance = ExtendedTokenizer()
    return _instance