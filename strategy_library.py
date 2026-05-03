STRATEGY_LIBRARY = [

    # -----------------------------
    # Reactivation / Recency Strategies
    # -----------------------------
    {
        "name": "Reactivation Email Campaign",
        "segment_focus": ["Inactive / Churn Risk", "Regular"],
        "objective": "Reduce recency",
        "description": "Send reminder emails to customers who have not purchased recently.",
        "recency_effect": -0.15,
        "frequency_effect": 0.03,
        "monetary_effect": 0.00,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Win-Back Discount Offer",
        "segment_focus": ["Inactive / Churn Risk"],
        "objective": "Customer reactivation",
        "description": "Offer a targeted discount to inactive customers to encourage return purchases.",
        "recency_effect": -0.14,
        "frequency_effect": 0.06,
        "monetary_effect": -0.02,
        "cost_level": "Medium",
        "risk_level": "Medium"
    },

    {
        "name": "Personalized Return Incentive",
        "segment_focus": ["Inactive / Churn Risk", "Regular"],
        "objective": "Encourage returning customers",
        "description": "Provide personalized offers based on previously purchased products.",
        "recency_effect": -0.13,
        "frequency_effect": 0.05,
        "monetary_effect": 0.02,
        "cost_level": "Medium",
        "risk_level": "Low"
    },

    {
        "name": "Seasonal Re-Engagement Campaign",
        "segment_focus": ["Inactive / Churn Risk", "Low Value"],
        "objective": "Seasonal reactivation",
        "description": "Use seasonal promotions to bring back inactive customers.",
        "recency_effect": -0.10,
        "frequency_effect": 0.03,
        "monetary_effect": 0.01,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Product Reminder Notification",
        "segment_focus": ["Regular", "Low Value"],
        "objective": "Reduce purchase delay",
        "description": "Remind customers about products they previously purchased.",
        "recency_effect": -0.08,
        "frequency_effect": 0.04,
        "monetary_effect": 0.00,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Previously Preferred Product Promotion",
        "segment_focus": ["Regular"],
        "objective": "Encourage repeat purchases",
        "description": "Promote products that customers previously purchased or showed interest in.",
        "recency_effect": -0.09,
        "frequency_effect": 0.05,
        "monetary_effect": 0.02,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "App Push Reminder Campaign",
        "segment_focus": ["Regular", "Low Value"],
        "objective": "Increase engagement",
        "description": "Use push notifications to remind customers about shopping opportunities.",
        "recency_effect": -0.07,
        "frequency_effect": 0.03,
        "monetary_effect": 0.00,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    # -----------------------------
    # Frequency Growth Strategies
    # -----------------------------
    {
        "name": "Product Recommendation Campaign",
        "segment_focus": ["Regular", "VIP / High Value Loyal"],
        "objective": "Increase purchase frequency",
        "description": "Recommend products frequently purchased by similar customer segments.",
        "recency_effect": 0.00,
        "frequency_effect": 0.08,
        "monetary_effect": 0.05,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Cross-Sell Product Recommendation",
        "segment_focus": ["Regular"],
        "objective": "Encourage additional purchases",
        "description": "Recommend complementary products related to previously purchased items.",
        "recency_effect": 0.00,
        "frequency_effect": 0.07,
        "monetary_effect": 0.05,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Repeat Purchase Reminder",
        "segment_focus": ["Regular", "Low Value"],
        "objective": "Encourage recurring purchases",
        "description": "Send reminders to repurchase commonly bought items.",
        "recency_effect": -0.05,
        "frequency_effect": 0.06,
        "monetary_effect": 0.02,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Bundle Promotion Strategy",
        "segment_focus": ["Regular"],
        "objective": "Increase basket size",
        "description": "Offer bundled products at attractive prices to increase purchase frequency.",
        "recency_effect": 0.00,
        "frequency_effect": 0.07,
        "monetary_effect": 0.08,
        "cost_level": "Medium",
        "risk_level": "Low"
    },

    {
        "name": "Buy-More-Save-More Campaign",
        "segment_focus": ["Regular", "Low Value"],
        "objective": "Increase purchase volume",
        "description": "Encourage customers to buy more items by offering incremental discounts.",
        "recency_effect": 0.00,
        "frequency_effect": 0.09,
        "monetary_effect": 0.03,
        "cost_level": "Medium",
        "risk_level": "Medium"
    },

    {
        "name": "Loyalty Point Booster",
        "segment_focus": ["Regular"],
        "objective": "Increase engagement",
        "description": "Offer bonus loyalty points for making additional purchases.",
        "recency_effect": 0.00,
        "frequency_effect": 0.08,
        "monetary_effect": 0.03,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Category-Based Recommendation",
        "segment_focus": ["Regular"],
        "objective": "Encourage category exploration",
        "description": "Recommend products within categories the customer frequently buys.",
        "recency_effect": 0.00,
        "frequency_effect": 0.07,
        "monetary_effect": 0.04,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    # -----------------------------
    # Monetary Value Strategies
    # -----------------------------
    {
        "name": "Premium Upsell Strategy",
        "segment_focus": ["Regular", "VIP / High Value Loyal"],
        "objective": "Increase spending",
        "description": "Promote premium alternatives of previously purchased products.",
        "recency_effect": 0.00,
        "frequency_effect": 0.02,
        "monetary_effect": 0.15,
        "cost_level": "Low",
        "risk_level": "Medium"
    },

    {
        "name": "Premium Product Highlight",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Promote high-value items",
        "description": "Showcase high-end products to customers with strong purchasing power.",
        "recency_effect": 0.00,
        "frequency_effect": 0.03,
        "monetary_effect": 0.14,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Premium Bundle Upgrade",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Increase basket value",
        "description": "Offer upgraded bundles of high-value products.",
        "recency_effect": 0.00,
        "frequency_effect": 0.04,
        "monetary_effect": 0.16,
        "cost_level": "Medium",
        "risk_level": "Medium"
    },

    {
        "name": "High-Value Product Recommendation",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Increase average order value",
        "description": "Recommend products with higher price points.",
        "recency_effect": 0.00,
        "frequency_effect": 0.03,
        "monetary_effect": 0.12,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Limited Edition Promotion",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Drive premium purchases",
        "description": "Promote exclusive or limited-edition products.",
        "recency_effect": 0.00,
        "frequency_effect": 0.02,
        "monetary_effect": 0.17,
        "cost_level": "Medium",
        "risk_level": "Medium"
    },

    {
        "name": "Cart Value Threshold Promotion",
        "segment_focus": ["Regular"],
        "objective": "Increase order value",
        "description": "Encourage customers to spend more to unlock rewards such as free shipping.",
        "recency_effect": 0.00,
        "frequency_effect": 0.04,
        "monetary_effect": 0.10,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    # -----------------------------
    # VIP Retention Strategies
    # -----------------------------
    {
        "name": "VIP Loyalty Program",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Retain top customers",
        "description": "Provide exclusive benefits and early product access to VIP customers.",
        "recency_effect": -0.05,
        "frequency_effect": 0.06,
        "monetary_effect": 0.08,
        "cost_level": "Medium",
        "risk_level": "Low"
    },

    {
        "name": "VIP Early Access Campaign",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Strengthen loyalty",
        "description": "Allow VIP customers early access to product launches.",
        "recency_effect": -0.04,
        "frequency_effect": 0.05,
        "monetary_effect": 0.07,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "VIP Exclusive Bundle",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Increase premium purchases",
        "description": "Offer exclusive bundles for VIP customers.",
        "recency_effect": -0.03,
        "frequency_effect": 0.04,
        "monetary_effect": 0.13,
        "cost_level": "Medium",
        "risk_level": "Low"
    },

    {
        "name": "VIP Appreciation Reward",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Prevent customer drift",
        "description": "Provide reward-based incentives to maintain loyalty.",
        "recency_effect": -0.04,
        "frequency_effect": 0.05,
        "monetary_effect": 0.06,
        "cost_level": "Medium",
        "risk_level": "Low"
    },

    {
        "name": "High-Value Retention Offer",
        "segment_focus": ["VIP / High Value Loyal"],
        "objective": "Prevent churn of high-value customers",
        "description": "Offer exclusive deals to retain top spenders.",
        "recency_effect": -0.06,
        "frequency_effect": 0.05,
        "monetary_effect": 0.08,
        "cost_level": "Medium",
        "risk_level": "Medium"
    },

    # -----------------------------
    # Low Value Growth Strategies
    # -----------------------------
    {
        "name": "Affordable Combo Packs",
        "segment_focus": ["Low Value"],
        "objective": "Encourage entry-level purchases",
        "description": "Offer affordable product combinations to encourage repeat purchases.",
        "recency_effect": -0.04,
        "frequency_effect": 0.06,
        "monetary_effect": 0.03,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Entry-Level Product Promotion",
        "segment_focus": ["Low Value"],
        "objective": "Encourage purchase initiation",
        "description": "Promote lower-priced products to reduce purchase hesitation.",
        "recency_effect": -0.03,
        "frequency_effect": 0.05,
        "monetary_effect": 0.02,
        "cost_level": "Low",
        "risk_level": "Low"
    },

    {
        "name": "Basket Growth Campaign",
        "segment_focus": ["Low Value"],
        "objective": "Increase average basket size",
        "description": "Recommend low-cost add-on items to increase total order value.",
        "recency_effect": 0.00,
        "frequency_effect": 0.04,
        "monetary_effect": 0.05,
        "cost_level": "Low",
        "risk_level": "Low"
    }
]