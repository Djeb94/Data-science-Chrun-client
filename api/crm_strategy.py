from typing import List, Dict


def get_crm_strategy(client, churn_probability: float) -> Dict:
    """
    Traduit une probabilité de churn en une stratégie CRM.

    Le modèle IA prédit uniquement une probabilité.
    Cette fonction applique les règles métier afin de déterminer
    les actions commerciales à réaliser.
    """

    # ----------------------------
    # Niveau de risque
    # ----------------------------
    if churn_probability < 0.20:
        risk_level = "Faible"
        priority = "Basse"
        channel = "Aucune action"
        delay = "Surveillance"
    elif churn_probability < 0.35:
        risk_level = "Modéré"
        priority = "Normale"
        channel = "Email"
        delay = "Sous 7 jours"
    elif churn_probability < 0.60:
        risk_level = "Élevé"
        priority = "Haute"
        channel = "Téléphone"
        delay = "Sous 72 heures"
    else:
        risk_level = "Critique"
        priority = "Très haute"
        channel = "Téléphone + Email"
        delay = "Sous 24 heures"

    # ----------------------------
    # Recommandations métier
    # ----------------------------
    recommendations: List[str] = []

    if client.payment_failures >= 3:
        recommendations.append(
            "Contacter le client afin de résoudre les échecs de paiement."
        )

    if client.support_tickets >= 5:
        recommendations.append(
            "Prioriser le traitement des demandes du support."
        )

    if client.nps_score < 0:
        recommendations.append(
            "Déclencher une campagne de satisfaction client."
        )

    if client.monthly_logins < 5:
        recommendations.append(
            "Envoyer une campagne de réengagement avec mise en avant des fonctionnalités."
        )

    if (
        client.contract_type == "Monthly"
        and churn_probability >= 0.35
    ):
        recommendations.append(
            "Proposer une offre de migration vers un abonnement annuel avec remise."
        )

    if (
        client.discount_applied == "No"
        and churn_probability >= 0.60
    ):
        recommendations.append(
            "Accorder une offre commerciale personnalisée."
        )

    if not recommendations:
        recommendations.append(
            "Aucune action immédiate. Maintenir un suivi classique."
        )

    return {
        "risk_level": risk_level,
        "priority": priority,
        "channel": channel,
        "delay": delay,
        "recommendations": recommendations,
        "business_rule": (
            "Les recommandations sont générées à partir de règles CRM "
            "appliquées sur la probabilité prédite par le modèle IA."
        ),
    }